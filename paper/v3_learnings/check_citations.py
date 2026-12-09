"""Check the paper's bibliography against OpenReview/DBLP, arXiv and Crossref (TODO item 3, metadata part).

    uv run --no-sync python paper/v3_learnings/check_citations.py

For every entry of references.bib: is it cited, does it exist, do title, first author and year match the
record (OpenReview search, which mirrors DBLP; else the arXiv id; else Crossref; else arXiv title search)? Also lists \\cite keys
missing from the bib. Writes check_citations.md next to this file (first line `pass` or `fail: ...`).
It does not check that the text says what the cited paper says; that needs a reader.
"""

import difflib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent
# entries no open index serves; checked by hand against the journal record
MANUAL = {"holm1979simple": "Scand. J. Statist. 6(2):65-70 (1979); JSTOR only, not in Crossref or arXiv"}
UA = {"User-Agent": "bib-check/0.1 (research script)"}


def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read().decode("utf-8")
        except Exception:  # rate limits, timeouts
            time.sleep(3 * (i + 1))
    return None


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"[{}\\]", "", s.lower())).strip()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def parse_bib(text):
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, flags=re.S):
        f = dict((k.lower(), v.strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", m.group(3), flags=re.M))
        f["_type"] = m.group(1)
        out[m.group(2).strip()] = f
    return out


def first_surname(authors):
    a = authors.split(" and ")[0].strip()
    return norm(a.split(",")[0] if "," in a else a.split()[-1])


def arxiv(aid):
    x = get(f"http://export.arxiv.org/api/query?id_list={aid}")
    if not x:
        return None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.fromstring(x).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    return {"title": " ".join(e.find("a:title", ns).text.split()),
            "authors": [n.find("a:name", ns).text for n in e.findall("a:author", ns)],
            "year": e.find("a:published", ns).text[:4], "venue": "arXiv " + aid}


def crossref(title, author):
    q = urllib.parse.urlencode({"query.bibliographic": norm(title) + " " + author, "rows": 5,
                                "select": "title,author,issued,container-title"})
    x = get("https://api.crossref.org/works?" + q)
    if not x:
        return None
    best = None
    for i in json.loads(x)["message"]["items"]:
        t = (i.get("title") or [""])[0]
        rec = {"title": t, "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in i.get("author", [])],
               "year": str(((i.get("issued") or {}).get("date-parts") or [[""]])[0][0]),
               "venue": (i.get("container-title") or [""])[0], "score": sim(title, t)}
        if best is None or rec["score"] > best["score"]:
            best = rec
    return best


def arxiv_search(title):
    # arXiv indexes hyphenated words as one token, so search only on plain words
    toks = (re.sub(r"[{}\\:,.?()]", "", w) for w in title.lower().split() if "-" not in w)
    words = [w for w in toks if len(w) > 3 and w.isalnum()][:4]
    # exact phrase of the title (after any "Name:" prefix), then the plain-word query
    phrase = re.sub(r"[{}\\]", "", title.split(":", 1)[-1]).strip().lower()
    entries = []
    for q in (f'ti:"{phrase}"', " AND ".join(f"ti:{w}" for w in words)):
        x = get("http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 5}))
        if x:
            entries += ET.fromstring(x).findall("{http://www.w3.org/2005/Atom}entry")
        time.sleep(3)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    best = None
    for e in entries:
        t = " ".join(e.find("a:title", ns).text.split())
        rec = {"title": t, "authors": [n.find("a:name", ns).text for n in e.findall("a:author", ns)],
               "year": e.find("a:published", ns).text[:4],
               "venue": "arXiv " + e.find("a:id", ns).text.rsplit("/", 1)[-1], "score": sim(title, t)}
        if best is None or rec["score"] > best["score"]:
            best = rec
    return best


def openreview(title):
    """OpenReview search; it mirrors DBLP records (invitation dblp.org/-/record), which carry the venue."""
    x = get("https://api.openreview.net/notes/search?" + urllib.parse.urlencode(
        {"term": re.sub(r"[{}\\]", "", title), "type": "terms", "content": "title", "limit": 10}))
    if not x:
        return None
    best = None
    for n in json.loads(x).get("notes", []):
        c = n.get("content", {})
        t = c.get("title", "")
        t = t.get("value", "") if isinstance(t, dict) else t
        au = c.get("authors", [])
        au = au.get("value", []) if isinstance(au, dict) else au
        bt = c.get("_bibtex", "")
        bt = bt.get("value", "") if isinstance(bt, dict) else bt
        if not au and bt:
            m = re.search(r"author=\{(.*?)\},", bt, flags=re.S)
            au = [a.strip() for a in m.group(1).split(" and ")] if m else []
        y = re.search(r"year=\{(\d{4})\}", bt)
        v = c.get("venue", "")
        v = v.get("value", "") if isinstance(v, dict) else v
        rec = {"title": t.rstrip("."), "authors": au, "year": y.group(1) if y else "", "venue": v,
               "score": sim(title, t), "dblp": n.get("invitation", "").startswith("dblp")}
        better = best is None or rec["score"] > best["score"] + 0.02
        tie_pref = best is not None and abs(rec["score"] - best["score"]) <= 0.02 and rec["dblp"] and not best["dblp"]
        if better or tie_pref:
            best = rec
    return best


def surnames(authors):
    out = []
    for a in authors:
        a = a.strip()
        if a.lower() in ("others", ""):
            continue
        out.append(norm(a.split(",")[0] if "," in a else a.split()[-1]))
    return out


def main():
    bib = parse_bib((HERE / "references.bib").read_text(encoding="utf-8"))
    tex = (HERE / "main_learnings.tex").read_text(encoding="utf-8")
    cited = {k.strip() for g in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex) for k in g.split(",")}
    rows, problems = [], []
    for k in sorted(set(cited) - set(bib)):
        problems.append(f"`{k}` cited but not in references.bib")
    for key, f in bib.items():
        if key in MANUAL:
            rows.append(f"| `{key}` | by hand | - | - | {MANUAL[key]} |")
            continue
        title, year = f.get("title", ""), f.get("year", "")
        aid = re.search(r"(\d{4}\.\d{4,5})", f.get("journal", "") + " " + f.get("note", "") + " " + f.get("eprint", ""))
        rec, src = openreview(title), "OpenReview/DBLP"
        if rec is None or rec["score"] < 0.9:
            a2 = arxiv(aid.group(1)) if aid else None
            if a2 and (rec is None or sim(title, a2["title"]) > rec["score"]):
                rec, src = a2, "arXiv"
        if rec is None or sim(title, rec["title"]) < 0.9:
            d = crossref(title, first_surname(f.get("author", "")))
            if d and (rec is None or d["score"] > sim(title, rec["title"])):
                rec, src = d, "Crossref"
            if rec is None or sim(title, rec["title"]) < 0.9:
                time.sleep(3)
                d = arxiv_search(title)
                if d and (rec is None or d["score"] > sim(title, rec["title"])):
                    rec, src = d, "arXiv search"
        time.sleep(2)
        notes = []
        if key not in cited:
            notes.append("not cited")
        if rec is None:
            notes.append("NOT FOUND")
            s = 0
        else:
            s = sim(title, rec["title"])
            if s < 0.9:
                notes.append(f"title differs ({s:.2f}): '{rec['title']}'")
            sb, sr = surnames(f.get("author", "").split(" and ")), surnames(rec["authors"])
            if sr and s >= 0.9:
                miss = [a for a in sb if a not in sr]
                if miss:
                    notes.append(f"authors not in record: {', '.join(miss)} (record: {'; '.join(rec['authors'])})")
                elif sb != sr[:len(sb)]:
                    notes.append(f"author order differs (record: {'; '.join(rec['authors'])})")
                elif "others" not in f.get("author", "") and len(sr) > len(sb):
                    notes.append(f"record lists {len(sr)} authors, bib {len(sb)}")
            elif sr and first_surname(f.get("author", "")) not in norm(rec["authors"][0]):
                notes.append(f"first author: bib '{f.get('author', '').split(' and ')[0]}', record '{rec['authors'][0]}'")
            if year and rec["year"] and year != rec["year"]:
                notes.append(f"year: bib {year}, record {rec['year']} ({rec['venue']})")
        bad = [n for n in notes if n != "not cited" and not n.startswith("year")]
        if bad:
            problems.append(f"`{key}`: " + "; ".join(bad))
        rows.append(f"| `{key}` | {src or '-'} | {rec['venue'] if rec else '-'} | {s:.2f} | {'; '.join(notes) or 'ok'} |")
        print(key, src, notes)
    status = "pass" if not problems else f"fail: {len(problems)} entries need a look"
    out = [status, "", "# check_citations.md - bibliography vs OpenReview-DBLP / arXiv / Crossref", "",
           "Metadata check only (exists, title, authors, year, venue as recorded). Year notes are informational: a preprint "
           "year often differs from the venue year. Whether the text represents each paper correctly is not "
           "checked here. DBLP itself and Semantic Scholar refuse unkeyed scripts; OpenReview serves the DBLP records.", "", *[f"- {p}" for p in problems], "",
           "| key | source | record venue | title sim | notes |", "|---|---|---|---|---|", *rows]
    (HERE / "check_citations.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(status)


if __name__ == "__main__":
    main()
