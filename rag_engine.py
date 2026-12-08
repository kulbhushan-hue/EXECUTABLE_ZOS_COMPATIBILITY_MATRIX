"""
RAG & Product Bot layer:
1. Product-list lookup: parses any pasted product list (with or without vendor/VRM,
   no Excel required) and outputs complete compatibility, PTF, EOS, latest version,
   and vendor source details deterministically from the structured matrix.
2. Live vendor website PTF fallback: when a row requires PTFs without concrete PTF
   numbers listed locally, checks the vendor's public compatibility webpage live.
3. Plain-English Q&A: TF-IDF retrieval over matrix rows + deterministic grouped
   summary (or optional local Ollama Granite/Llama answer when running).
"""

from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from compatibility_db import (SOURCES, VER, CompatibilityDB, extract_ptf_ids,
                              parse_product_list, verdict)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "granite3.3:8b")   # or e.g. "llama3.1:8b"

SYSTEM_PROMPT = """You are a mainframe (z/OS) product-compatibility assistant for z/OS migrations.
You receive ROWS from a compatibility matrix. They are ground truth:
- 'R3.2', 'z/OS 3.1' and 'z/OS 2.5' are each Yes / No / In Progress / Unverified. Unverified means NO vendor statement was found - never present it as compatible.
- 'PTF' says whether the vendor lists PTFs needed for z/OS 3.2.
Rules:
- Answer ONLY from the rows. If they do not answer the question, say so and point to the vendor link in the rows.
- Never invent products, versions, PTF numbers or dates.
- Group by vendor. Call out products that are Yes on an older z/OS (2.5 or 3.1) but No on a newer one, and any that need PTFs.
- End with one line telling the user to confirm against the live vendor page before production changes, and
  include the source links from the rows you used.
- Be concise: a short intro, then a clean grouped list."""

QUESTION_WORDS = re.compile(
    r"\b(which|what|does|do|is|are|can|will|how|why|when|where|who|show|list all|tell me|explain|compare)\b|\?",
    re.I,
)

CONCRETE_PTF_RE = re.compile(
    r"\b(?:(?:LU|SO|RO|RI|QO|QI|TS|UI|UJ|UO|PH|OA|DT|TZ|BQU|BQM|BPJ|BQO|PG|WI|TD|TJ|TE|TN)\d{4,6}|"
    r"SDF\w+|PS\d{4}|Z7\w{4,6}|X4\w{4,6})\b",
    re.I,
)


def has_concrete_ptf_number(ptf_text: str) -> bool:
    return bool(CONCRETE_PTF_RE.search(str(ptf_text or "")))


@lru_cache(maxsize=32)
def _fetch_url_text(url: str, timeout: int = 6) -> tuple[str, str]:
    """Fetch a public vendor webpage (returns (visible_text, error_note))."""
    if not url or not url.lower().startswith(("http://", "https://")):
        return "", "No public URL"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")
        return raw, ""
    except Exception as e:
        return "", str(e)


@lru_cache(maxsize=128)
def fetch_live_vendor_ptfs(vendor: str, product: str, vrm: str, link: str, version: str = "3.2") -> tuple[list[str], str]:
    """Search the vendor's public compatibility website live for PTF/APAR/FIXCAT IDs."""
    # 1. Broadcom public grid holds inline PTFLIST anchors
    if vendor.lower() == "broadcom":
        raw, err = _fetch_url_text("https://ftpdocs.broadcom.com/phpdocs/0/MSPSaccount/COMPAT/zos_compat.HTML", timeout=10)
        if raw:
            v_tag = f"V{version[0]}R{version[2]}" if len(version) == 3 and "." in version else version
            needle = f"{product.split('(')[0].strip()} {vrm}".lower()
            for chunk in raw.split('<li class="list-group-item">')[1:]:
                if needle in chunk.lower() and v_tag.lower() in chunk.lower():
                    found = list(dict.fromkeys(re.findall(r"\b(?:LU|SO|RO)\d{5}\b", chunk)))
                    if found:
                        return found, "Fetched live from Broadcom zos_compat.HTML"

    # 2. Check row's official vendor URL + vendor's public SOURCES URLs
    candidate_urls = [u for u in [link] + [s[2] for s in SOURCES if s[0].lower() == vendor.lower()] if u]
    seen = set()
    checked_notes = []
    for url in candidate_urls[:2]:
        if url in seen:
            continue
        seen.add(url)
        raw, err = _fetch_url_text(url, timeout=5)
        if err:
            checked_notes.append(f"{url} ({err})")
            continue
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", cleaned)).strip()
        hits = list(dict.fromkeys(CONCRETE_PTF_RE.findall(text)))
        fixcats = list(dict.fromkeys(re.findall(r"\b(?:CA|IBM|BMC)\.(?:TargetSystem-RequiredService|TargetSystem-Exploitation|Coexistence)\.[^\s),;\"'<]+", text, re.I)))
        combined = hits[:8] + fixcats[:4]
        if combined:
            return combined, f"Fetched live from {url}"
        checked_notes.append(f"{url} (no public PTF numbers listed)")

    portal_hint = {
        "bmc": "BMC publishes per-product PTFs behind BMC Support Central (PAC / SPAC / KA295756) and via SMP/E RECEIVE ORDER using the BMC FIXCAT.",
        "ibm": "IBM distributes rolling per-APAR PTFs via SMP/E FIXCAT / PSP buckets and SPCR.",
        "rocket": "Rocket publishes per-release PTF lists inside the My Rocket Software customer portal.",
        "asg": "Rocket/ASG publishes per-release PTF lists inside the My Rocket Software customer portal.",
        "precisely": "Precisely distributes cumulative service packs / PTFs via the Precisely Data Experience (PDX) portal.",
    }.get(vendor.lower(), "Confirm exact per-product PTFs on the vendor support portal.")
    checked_str = "; ".join(checked_notes) if checked_notes else "checked vendor URL"
    return [], f"Live site check ({checked_str}) — {portal_hint}"


@dataclass
class RagIndex:
    df: pd.DataFrame
    vectorizer: TfidfVectorizer
    matrix: object

    @classmethod
    def build(cls, df: pd.DataFrame) -> "RagIndex":
        d = df.reset_index(drop=True)
        texts = d.apply(
            lambda r: (f"{r['vendor']} {r['product']} version {r['vrm']} z/OS 3.2 {r['zos32']} z/OS 3.1 {r['zos31']} z/OS 2.5 {r['zos25']} "
                       f"PTF {r['ptf_required']} {r['ptf_required_31']} {r['ptf_required_25']} "
                       f"EOS {r['eos_date']} latest {r['latest_version']} {r['comments']}"),
            axis=1,
        ).tolist()
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        return cls(df=d, vectorizer=vec, matrix=vec.fit_transform(texts))

    def retrieve(self, query: str, top_k: int = 12) -> pd.DataFrame:
        sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        idx = [i for i in sims.argsort()[::-1][:top_k] if sims[i] > 0]
        return self.df.iloc[idx]


def is_product_list_query(text: str) -> bool:
    """True when the user entered a product list (or bare product/vendor name) rather than a prose question."""
    t = str(text or "").strip()
    if not t:
        return False
    items = parse_product_list(t)
    if len(items) >= 2:
        return True
    return not bool(QUESTION_WORDS.search(t))


def format_product_list_answer(
    per_item: list[dict],
    misses: list[str],
    matched_df: pd.DataFrame,
    version: str = "3.2",
    live_lookup: bool = True,
) -> str:
    """Build a complete, readable Markdown breakdown for a pasted product list (no Excel/LLM needed)."""
    scol, pcol, _prev, _ = VER[version]
    if matched_df.empty and not misses:
        return "Paste one or more product or vendor names (one per line or comma-separated) to see all compatibility, PTF, and EOS details."

    lines = []
    if not matched_df.empty:
        s = CompatibilityDB.summarize(matched_df, version)
        lines.append(
            f"**Found {s['total']} matching product release(s) for target z/OS {version}:** "
            f"✅ Compatible: **{s['yes']}** (🔧 Need PTFs: **{s['ptf']}**) · "
            f"⛔ Not compatible: **{s['no']}** · ⏳ In progress: **{s['in_progress']}**\n"
        )

    for entry in per_item:
        q = entry["query"]
        rows = entry["rows"]
        note = entry.get("note", "")
        lines.append(f"### {q}")
        if note:
            lines.append(f"> ℹ️ {note}\n")
        v_series = verdict(rows, version)
        for (_, r), v_label in zip(rows.iterrows(), v_series):
            lines.append(f"- **{r['vendor']} | {r['product']} `{r['vrm']}`** — {v_label}")
            lines.append(
                f"  - **Compatibility:** z/OS 3.2: `{r['zos32']}` · z/OS 3.1: `{r['zos31']}` · z/OS 2.5: `{r['zos25']}`"
            )
            ptf_ids = extract_ptf_ids(r[pcol])
            if str(r[pcol]).startswith("Yes"):
                lines.append(f"  - **PTF Required (R{version}):** **Yes** — PTF / Fix IDs: `{ptf_ids}`")
                lines.append(f"  - **PTF Details:** {r[pcol]}")
                if live_lookup and not has_concrete_ptf_number(r[pcol]):
                    live_ids, live_note = fetch_live_vendor_ptfs(r["vendor"], r["product"], r["vrm"], r["link"], version)
                    if live_ids:
                        lines.append(f"  - **Live Vendor Website PTFs:** `{', '.join(live_ids)}` ({live_note})")
                    else:
                        lines.append(f"  - **Live Vendor Website Check:** {live_note}")
            else:
                lines.append(f"  - **PTF Required (R{version}):** {r[pcol]}")
            lines.append(f"  - **EOS Date:** {r['eos_date']} · **Latest Version:** `{r['latest_version']}`")
            if r["comments"]:
                lines.append(f"  - **Notes:** {r['comments']}")
            if r["link"]:
                lines.append(f"  - **Official Source:** [{r['link']}]({r['link']}) ({r['data_status']}, checked {r['last_checked']})")
        lines.append("")

    if misses:
        lines.append("### Not found in matrix")
        for m in misses:
            lines.append(f"- ⚠️ {m}")
        lines.append("")

    lines.append("*Always confirm against the live vendor page before production changes.*")
    return "\n".join(lines)


def format_question_fallback(rows: pd.DataFrame, version: str = "3.2") -> str:
    """Deterministic grouped summary for plain-English questions when Ollama is offline."""
    if rows.empty:
        return "No matching rows were found in the matrix. Try entering product names directly (one per line or comma-separated)."
    scol, pcol, _, _ = VER[version]
    s = CompatibilityDB.summarize(rows, version)
    lines = [
        f"Matched **{s['total']}** row(s) for **z/OS {version}** "
        f"(✅ Compatible: **{s['yes']}**, 🔧 Need PTFs: **{s['ptf']}**, ⛔ Not compatible: **{s['no']}**, ⏳ In progress: **{s['in_progress']}**):\n"
    ]
    v_series = verdict(rows, version)
    rows_with_v = rows.copy()
    rows_with_v["_verdict"] = v_series.values
    for vendor, grp in rows_with_v.groupby("vendor", sort=False):
        lines.append(f"**{vendor}**")
        for _, r in grp.iterrows():
            ptf_badge = f" (`{extract_ptf_ids(r[pcol])}`)" if str(r[pcol]).startswith("Yes") else ""
            lines.append(
                f"- **{r['product']} `{r['vrm']}`** — {r['_verdict']} | "
                f"R3.2: `{r['zos32']}`, R3.1: `{r['zos31']}`, R2.5: `{r['zos25']}` | "
                f"PTF (R{version}): {r[pcol]}{ptf_badge} | EOS: {r['eos_date']} | Latest: `{r['latest_version']}` "
                f"([Source]({r['link']}))"
            )
        lines.append("")
    lines.append("*Always confirm against the live vendor page before production changes.*")
    return "\n".join(lines)


def _rows_text(rows: pd.DataFrame) -> str:
    return "\n".join(
        f"- {r['vendor']} | {r['product']} {r['vrm']} | z/OS 2.5: {r['zos25']} | z/OS 3.1: {r['zos31']} | R3.2: {r['zos32']} | "
        f"PTF: {r['ptf_required']} | EOS: {r['eos_date']} | latest: {r['latest_version']} | "
        f"{r['comments']} | source: {r['link']} ({r['data_status']})"
        for _, r in rows.iterrows()
    )


def llm_available() -> bool:
    """True if a local Ollama server is reachable."""
    try:
        urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=2)
        return True
    except Exception:
        return False


def generate_answer(question: str, rows: pd.DataFrame, model: str | None = None) -> str:
    """Ask a local model (Granite / Llama via Ollama). No data leaves your machine."""
    import json

    body = _rows_text(rows) if not rows.empty else "(no matching rows)"
    payload = {
        "model": model or DEFAULT_MODEL,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nMATRIX ROWS:\n{body}"},
        ],
    }
    req = urllib.request.Request(OLLAMA_HOST + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"]


def answer_query(
    query: str,
    db: CompatibilityDB,
    version: str = "3.2",
    top_k: int = 20,
    use_llm: bool = False,
    live_lookup: bool = True,
) -> tuple[str, pd.DataFrame]:
    """Handle either a pasted product list (all details without Excel) or a plain-English question."""
    if is_product_list_query(query):
        matched, misses, per_item = db.match_product_list(query)
        if not matched.empty or misses:
            return format_product_list_answer(per_item, misses, matched, version=version, live_lookup=live_lookup), matched

    rows = RagIndex.build(db.df).retrieve(query, top_k)
    if rows.empty:
        return "No matching rows found. Try entering product or vendor names (one per line or comma-separated).", rows

    if use_llm:
        try:
            return generate_answer(query, rows), rows
        except Exception:
            pass
    return format_question_fallback(rows, version=version), rows
