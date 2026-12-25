"""Extract complete, non-redundant quotations. Never rewrite the cited text."""
import math
import re

from common import clean

# Common terms in requests and legal boilerplate cannot establish a topic.
REQUEST = set("""tell describe explain discuss find give show please does did say says said state states
    legal law court supreme india indian case cases high judge judgment judgement judgments judgements
    source sources local supplied document documents extract extracts passage passages provision provisions
    decision decisions decide decides decided hold holds holding held ruled ruling verdict outcome order
    section sections article articles quote quotes according reference references evidence issue issues
    question provide provided cite cited citation citations year date reported summarize summarise summary
    applicable apply happened happens mean means meaning details briefly brief main regarding relevant
    matter example specific search actual exact text information facts fact background principle principles
    research result results party parties petitioner respondent appellant respondents discuss tribunal
    position view verdict key reason reasons conclude concluded conclusion reasoning""".split())
# Short queries need a legal subject, since one noun often occurs in unrelated narratives.
LEGAL_TOPIC = re.compile(
    r"\b(?:sections?|articles?|statut\w*|acts?|contract\w*|agreement\w*|damages?|liabilit\w*|arbitrat\w*|"
    r"limitation|jurisdiction|injunction\w*|tort\w*|negligen\w*|consideration|impossibilit\w*|penalt\w*|"
    r"compensation|forfeit\w*|breach\w*|relief|evidence|fraud|coercion|consent|rights?|constitutional|"
    r"convict\w*|bail|appeals?|dismissal|sentenc\w*|prosecution|petition\w*|accused|trial|offen[cs]\w*|"
    r"res judicata|writ|litigation|estoppel|criminal|property|tax\w*|ipc|cpc|crpc|decree|remedies|remedy|"
    r"dues|interest|mortgage|banking|loan\w*|payment\w*|claim\w*|patent\w*|unlawful|validity|tenancy)\b",re.I)
LIMIT = re.compile(r"\b(?:not|unless|however|except|cannot|no|only|but|neither|without)\b",re.I)
ABBREV = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|M/s|Co|Ltd|Pvt|Rs|Nos?|Sec|Art|vs|Ors|Anr|etc|viz|para|pp|P\.Ws?|D\.Ws?|Exh|Ext)\b|\b[A-Za-z])\.$",re.I)
END = re.compile(r"""[.!?](?:["”’)\]]+)?(?=\s|$)|\n[ \t]*\n""")
HEADER = re.compile(r"""(?ix)
    \b(?:petitioners?|respondents?|appellants?|citation|bench|coram|judgm[e]?nt|act|held|headnote|date\s+of\s+judgment)\s*:
    | \b(?:reportable|appellate\s+jurisdiction|in\s+the\s+supreme\s+court\s+of\s+india|page\s+\d+\s+of\s+\d+)\b
    | \b(?:[A-Z]\s+){4,}[A-Z]\b
    | \b(?:civil|criminal)\s+appeal\s+no\.?\s*\d
    | \.{3,}|…|_{3,}""")
VERB = re.compile(r"\b(?:is|are|was|were|be|being|has|had|have|do|does|did|can|could|cannot|shall|should|"
                  r"will|would|must|may|might|need|ought|hold|find|filed|paid|held|allow|dismiss|direct|set|quash|agree|"
                  r"conclude|reject|accept|restore|declare|appears?|means?|succeeds?|fails?|stands?|requires?|"
                  r"provides?|includes?|applies|arises?|entitles?|[a-z]{4,}ed)\b",re.I)
DISPOSITION = re.compile(r"""(?ix)
    \b(?:we|I)\s+(?:\w+\s+){0,4}(?:allow|dismiss|hold|quash|set\s+aside|direct|reject|restore|conclude|find)\b
    |\b(?:appeals?|petitions?|applications?|suit|reference|judgment|orders?|conviction|sentence|decree)\b
      [^.;]{0,80}\b(?:allowed|dismissed|set\s+aside|quashed|disposed\s+of|modified|restored|rejected|affirmed|upheld|fails?|succeeds?)\b
    |\b(?:it\s+is\s+held|in\s+the\s+result|we\s+are\s+of\s+the\s+(?:view|opinion))\b""")
OUTCOME_SEARCH = "appeal allowed dismissed disposed petition set aside held judgment result order quashed decided"
FACT_SEARCH = "facts background appellant respondent arose filed plaintiff defendant dispute proceedings"


def terms_for(lib,text):
    return set(lib.tokens(text))-REQUEST


def sentences(source,a,b):
    """Walk actual full-source boundaries. End-of-chunk never counts as punctuation."""
    previous = source[:a].rstrip()
    intact = not previous or previous[-1] in '.!?”"' or source[:a].endswith("\n\n")
    start = a
    for m in END.finditer(source,a):
        if m.end()>b:
            break
        raw = source[start:m.end()]
        if m[0]=="." and ABBREV.search(raw) and not re.match(r"^\s*[A-Z]\.$",raw):
            continue
        if intact and not m[0].startswith("\n"):
            # Remove layout prefixes by advancing the start. Endpoints still slice the original.
            prefix = re.match(r"\s*(?:(?:\(?\d{1,3}[.)]|[(][a-zivx]{1,4}[)])\s+)?[\"“‘]*",raw)
            s = start+prefix.end()
            marker = re.match(r"(?:by\s+(?:the\s+)?court|order|judg[e]?ment)\s*[.:\-–—]+\s*",source[s:m.end()],re.I)
            if marker:
                s += marker.end()
            sentence = source[s:m.end()]
            if complete(sentence):
                yield s,m.end(),sentence
        start = m.end()
        intact = True


def complete(text):
    t = clean(text)
    short_order = bool(DISPOSITION.search(t))
    if not (18 if short_order else 28)<=len(t)<=480 or not re.match(r"[A-Z][a-z]",t) or t.isupper():
        return False
    if re.search(r"\bJ\.?\s*[\[(][A-Z]|(?:NEW DELHI|New Delhi)[,;]\s+[A-Z][a-z]+ \d",t):
        return False
    if HEADER.search(t) or not VERB.search(t) or len(t.split())<(4 if short_order else 6):
        return False
    if t.count("(")!=t.count(")") or t.count("[")!=t.count("]") or t.endswith((".."," v."," vs.")):
        return False
    if re.search(r"\b(?:v\.|vs\.|versus)\s+[A-Z]|\b(?:AIR|SCC|SCR)\s+\d",t):
        return False
    if re.search(r"(?:\b(?:and|or|of|the|in|to|that|by|a|No|Nos|Mr|Ms|Dr|Rs|Sec)|[,;:])\.$",t):
        return False
    return True


def similar(a,b):
    x,y = " ".join(re.findall(r"\w+",a.casefold())), " ".join(re.findall(r"\w+",b.casefold()))
    if x in y or y in x:
        return True
    left,right = set(x.split()),set(y.split())
    return len(left&right) / max(1,len(left|right)) >= .75


def supported(lib,terms,q,passage,text,scoped):
    """Require substantive overlap in one source. A title alone cannot answer a new topic."""
    if not terms or (not scoped and len(terms)<4 and not LEGAL_TOPIC.search(q)):
        return False
    known = {t for t in terms if t in lib.vec.vocabulary_}
    if len(known)<math.ceil(len(terms)*.7) or (len(terms)<=3 and terms-known):
        return False
    present = terms & set(lib.tokens(passage))
    hit = terms & set(lib.tokens(text))
    # Preserve specificity for short questions and geographic / proper-name qualifiers.
    modifiers = {w.lower() for w in re.findall(r"(?<!^)\b[A-Z][a-z]{3,}\b",q)} & terms
    if not modifiers.issubset(present) or (len(terms)<=4 and present!=terms):
        return False
    if len(present)<math.ceil(len(terms)*.60) or len(hit)<min(3,len(terms)):
        return False
    for n in re.findall(r"\b(?:section|article|sec\.?)\s+(\d+[a-z]?)\b",q,re.I):
        target = r"\b(?:s\.|sec\.?|section|article)\s*"+re.escape(n)+r"\b"
        if not re.search(target,passage,re.I) and not re.search(r"(?m)^\s*"+re.escape(n)+r"\.\s",passage):
            return False
    return True


def extract(lib,q,ids,graph_ids=(),intent="topic"):
    terms = terms_for(lib,q)
    candidates = {}
    for rank,i in enumerate(ids[:20]):
        k,a,b = lib.chunks[i]
        source = lib.docs[k]["text"]
        passage = source[a:b]
        for s,e,text in sentences(source,a,b):
            t = clean(text)
            location = s/len(source)
            if intent=="outcome":
                if not DISPOSITION.search(t) or re.search(r"\b(?:argued|submitted|contended|learned counsel|prayed|urged|to set aside|would allow|would dismiss)\b",t,re.I):
                    continue
                # A report of an earlier order is unsafe as the current disposition.
                if re.search(r"\b(?:trial court|high court|lower court|tribunal)\b.{0,60}\b(?:dismissed|allowed|held|rejected)\b",t,re.I):
                    continue
                if re.search(r"\b(?:would\s+(?:\w+\s+){0,3}(?:allow|dismiss|reject)|dissent\w*)\b",t,re.I):
                    continue
                if location<.45 and not re.search(r"\b(?:we|I)\b",t):
                    continue
                strength = 10*location + 3*bool(re.search(r"\b(?:accordingly|hereby|therefore|result|we)\b",t,re.I))
                if re.search(r"\b(?:majority|accordingly|hereby|in the result)\b",t,re.I):
                    strength += 4
            elif intent=="facts":
                if location>.45 or DISPOSITION.search(t) or not re.search(
                        r"\b(?:appellant|respondent|plaintiff|defendant|petitioner|parties|accused|dispute)\b",t,re.I):
                    continue
                strength = 8*(1-location)
            else:
                if not supported(lib,terms,q,passage,text,intent=="case_topic"):
                    continue
                overlap = terms.intersection(lib.tokens(text))
                strength = sum(lib.vec.idf_[lib.vec.vocabulary_[w]] for w in overlap)
                if LIMIT.search(t):
                    strength *= 1.12
            value = float(strength/(1+rank/55)/(1+max(0,len(t)-220)/580))
            item = dict(chunk=i,text=text,start=s,end=e,limiting=bool(LIMIT.search(t)),
                        graph=i in graph_ids,score=value)
            old = candidates.get((k,s,e))
            if not old or (item["graph"],value)>(old["graph"],old["score"]):
                candidates[k,s,e] = item

    ranked = sorted(candidates.values(),key=lambda x:-x["score"])
    selected = []
    if not ranked:
        return []
    def add(item):
        if not any(similar(item["text"],x["text"]) for x in selected):
            selected.append(item)

    linked = next((x for x in ranked if x["graph"]),None)
    if linked:
        add(linked)
    add(ranked[0])
    if intent in ("topic","case_topic") and not any(x["limiting"] for x in selected):
        limiting = next((x for x in ranked if x["limiting"] and x["score"]>=ranked[0]["score"]*.58),None)
        if limiting:
            add(limiting)
    for item in ranked:
        if len(selected)>=3:
            break
        if intent=="outcome" and item["score"]<ranked[0]["score"]*.65:
            continue
        add(item)
    return selected
