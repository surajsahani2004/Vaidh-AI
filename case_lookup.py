"""Conservative case identification from the supplied judgment metadata only."""
import re
from dataclasses import dataclass

from common import clean

VERSUS = re.compile(r"(?<!\w)(?:versus|vs?\.?|v/s\.?)(?=\s|$)",re.I)
YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
ALIAS = re.compile(r"\s*(?:@|\balias\b|\baka\b)\s*",re.I)
# Order matters. Report years often differ from the year of decision.
REPORT = re.compile(r"""(?ix)
    (?<!\w)(?:
        (?P<air>air(?:online)?)\s*(?P<ay>\d{4})\s*(?P<ac>scw|sc|supreme\s+court)\s*(?P<ap>\d+[a-z]?)
      | (?P<by>\d{4})\s*air\s*(?P<bc>scw|sc)?\s*(?P<bp>\d+)
      | (?P<cy>\d{4})\s*(?P<cc>insc|scc\s*online\s*sc)\s*(?P<cp>\d+)
      | [(\[]?(?P<dy>\d{4})[)\]]?\s*(?P<dr>scc|scr|scale)?\s*
        [(\[]?(?P<dv>\d{1,2})[)\]]?\s*(?P<ds>scc|scr|scale)?\s*(?P<dp>\d+)
    )(?!\w)""")
BAD_REPORT = re.compile(r"\b(?:scc|scr|insc|aironline)\b|\bair\s+\d{4}",re.I)
CASE_HINT = re.compile(r"\b(?:case (?:of|titled|named)|judg(?:e)?ment in|ruling in|verdict in|decided in)\b",re.I)
NO_CASE = "I couldn't verify a matching judgment in the local library. Check the parties, decision year and citation."
AMBIGUOUS = "Several judgments match that description. Please specify both parties and the decision year or a full citation."


def reporter(match):
    m = match.groupdict()
    if m["ay"]:
        court = "scw" if m["ac"].lower()=="scw" else "sc"
        return (m["air"].lower(),m["ay"],court,m["ap"].lower())
    if m["by"]:
        return ("air",m["by"],(m["bc"] or "sc").lower(),m["bp"])
    if m["cy"]:
        return ("".join(m["cc"].lower().split()),m["cy"],m["cp"])
    if bool(m["dr"]) != bool(m["ds"]):
        return ((m["dr"] or m["ds"]).lower(),m["dy"],m["dv"],m["dp"])
    return None


def citations(text):
    return {key for m in REPORT.finditer(text) if (key:=reporter(m))}


def normalize(s):
    s = clean(s).casefold().replace("&"," and ")
    s = re.sub(r"\bm\s*/\s*s\.?\s+"," ",s)
    s = re.sub(r"\b(?:shri|smt|mst|mr|mrs|sh|ms|the)\b\.?"," ",s)
    s = re.sub(r"\b(?:and\s+)?(?:ors|anr|others|another|etc)\b\.?"," ",s)
    s = re.sub(r"\b(?:alias|aka)\b|@"," ",s)
    s = re.sub(r"(?<=\w)['’](?=\w)","",s)
    s = re.sub(r"\b([a-z])\.(?=[a-z]\.)",r"\1",s)
    words = re.findall(r"\w+",s)
    aliases = {"uoi":"union of india","govt":"government","ltd":"limited","pvt":"private",
               "up":"uttar pradesh","mp":"madhya pradesh","cbi":"central bureau of investigation"}
    return " ".join(aliases.get(w,w) for w in words)


def party_names(s):
    names = {normalize(p) for p in [s,*ALIAS.split(s)]}
    return {p.strip() for name in names for p in [name,re.sub(r" and$","",name)] if p.strip()}


def split_parties(text):
    # A middle initial V. inside a name is common. Prefer an explicit vs separator.
    if re.search(r"(?<!\w)(?:versus|vs\.?|v/s\.?)(?=\s|$)",text,re.I):
        return re.split(r"(?<!\w)(?:versus|vs\.?|v/s\.?)(?=\s|$)",text,flags=re.I)
    return VERSUS.split(text)


def variants(title):
    parts = split_parties(title)
    if len(parts)!=2:
        return []
    return [(left,right) for left in party_names(parts[0]) for right in party_names(parts[1])]


# Words connecting a case name to the user's request. Extra party words should
# not silently turn a different person's name into an indexed one.
BEFORE = set("""in of about from regarding on for under by to between named titled called concerning
    explain summarize summarise find show discuss analyse analyze give describe tell did does is was
    me fetch judgment judgement case decision verdict ruling held decided court india citation year""".split())
AFTER = set("""in on about regarding under over with and where when what how who which why for by decided
    case decision judgment judgement ruling hold held explain summarize summarise court citation verdict
    rule decide say concern facts summary date year issue outcome reported discuss explain related deal
    provide please concern conclude find regarding detail details tell stands order""".split())


def surrounding(left,right,a,b):
    """Remove exactly two parties and return any remaining question for extraction."""
    if not (left==a or left.endswith(" "+a)) or not (right==b or right.startswith(b+" ")):
        return None
    before,after = left[:-len(a)].strip(),right[len(b):].strip()
    if before and before.split()[-1] not in BEFORE:
        return None
    if after and after.split()[0] not in AFTER:
        return None
    return (before+" "+after).strip()


@dataclass(frozen=True)
class CaseMatch:
    key: str = ""
    focus: str = ""
    reason: str = ""


class CaseIndex:
    def __init__(self,docs):
        self.docs = docs
        self.names, self.reports = {}, {}
        for k,d in docs.items():
            if d["document_type"]!="judgment":
                continue
            self.names[k] = variants(d["title"])
            codes = citations(d.get("citations") or "")
            # Only accept a neutral citation from the record's own masthead.
            head = re.match(r"^\s*(?:(?:non[- ]?)?reportable\s+)?(\d{4}\s+INSC\s+\d+)\b",d["text"],re.I)
            if head:
                codes.update(citations(head[1]))
            self.reports[k] = codes

    def resolve(self,q):
        raw = clean(q)
        codes = citations(raw)
        text = REPORT.sub(lambda m:" " if reporter(m) else m[0],raw)
        if BAD_REPORT.search(text):
            return CaseMatch(reason=NO_CASE)
        parts = split_parties(text)
        if len(parts)>2 or (len(parts)==1 and re.search(r"\b(?:vs|versus)\b",text,re.I)):
            return CaseMatch(reason="Please ask about one judgment at a time.")
        pair = len(parts)==2
        # Retain years belonging to a registered party name, e.g. a company name.
        years = set(YEAR.findall(parts[-1]))
        if not pair:
            years = set(YEAR.findall(text))
        matched = {}
        if pair:
            left,right = map(normalize,parts)
            for k,names in self.names.items():
                for a,b in names:
                    l = YEAR.sub(" ",left) if not YEAR.search(a) else left
                    r = YEAR.sub(" ",right) if not YEAR.search(b) else right
                    focus = surrounding(clean(l),clean(r),a,b)
                    if focus is not None:
                        matched[k] = focus
                        break
            years.update(set(YEAR.findall(parts[0]))-{
                y for k in matched for y in YEAR.findall(self.docs[k]["title"])})
        else:
            plain = normalize(YEAR.sub(" ",text))
            # A single distinctive party is useful for "the <name> case".
            # Bare generic parties and names shared by many records fail closed.
            hint = bool(re.search(r"\b(?:case|judg(?:e)?ment|ruling|verdict)\b",plain))
            for k,names in self.names.items():
                for party in {p for pair_names in names for p in pair_names}:
                    if (not hint and plain!=party) or (len(party.split())<2 and not hint):
                        continue
                    if not set(party.split())-{"government","state","of","india","union","court","limited"}:
                        continue
                    before,sep,after = (" "+plain+" ").partition(" "+party+" ")
                    if sep and (not before or before.split()[-1] in BEFORE) and (not after or after.split()[0] in AFTER):
                        matched[k] = (before+" "+after).strip()
            if not matched and codes:
                matched = {k:plain for k in self.names}
            if not matched and not codes:
                if CASE_HINT.search(text) or re.search(r"\b[A-Z]\w+\s+[A-Z]\w+\s+case\b",text) or re.search(r"\b(?:held|decided|ruled) in\s+[A-Z]",text) or (
                        hint and years and not re.search(r"\b(?:act|section|article)\b",text,re.I)):
                    return CaseMatch(reason=NO_CASE)
                return None
        found = {k:topic for k,topic in matched.items() if codes.issubset(self.reports[k])
                 and (not years or years=={(self.docs[k].get("decision_date") or "")[:4]})}
        if len(found)!=1:
            return CaseMatch(reason=AMBIGUOUS if found else NO_CASE)
        key,focus = next(iter(found.items()))
        return CaseMatch(key,focus)
