import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.ingester.prompts import (
	PREREQUISITE_SYSTEM_PROMPT,
	PREREQUISITE_USER_PROMPT,
)

# --- Constants --------------------------------------------------------------

PREREQUISITE_MODEL = "gpt-5-mini"
MIN_CONFIDENCE = 0.6  # edges below this are dropped
MAX_CANDIDATES = 15  # candidates shown to the LLM per target concept
MAX_PREREQUISITES = 4  # direct prerequisites kept per concept
MAX_PROMPT_PROPOSITIONS = 12  # target propositions shown in the prompt
LATER_CANDIDATE_PENALTY = 20  # in propositions; material sometimes uses an idea before defining it
MAX_TERM_WORDS = 5  # longer "defined terms" are usually whole clauses
MIN_SINGLE_WORD_LENGTH = 10  # one-word terms must look technical, e.g. "externalities"

DEFINITION_RE = re.compile(
	r"^(?:an?\s+|the\s+)?(?P<term>[a-z][a-z0-9\-\s']{1,80}?)\s+"
	r"(?:is defined as|is called|refers to|is|are|means|equals)\s",
	re.IGNORECASE,
)
CALLED_RE = re.compile(
	r"\b(?:is|are) (?:called|known as|termed)\s+(?:an?\s+|the\s+)?(?P<term>[^.,;:()]+)",
	re.IGNORECASE,
)
ACRONYM_RE = re.compile(r"\((?P<acronym>[A-Z][A-Z0-9*]{1,7})\)")
EXAMPLE_RE = re.compile(
	r"\s*(?:an?\s+|one\s+|another\s+)?(?:example|examples|instance|case)\b",
	re.IGNORECASE,
)
NON_WORD_RE = re.compile(r"[^a-z0-9*\s]")
SPACE_RE = re.compile(r"\s+")

STOP_TERMS = {
	"it", "this", "that", "they", "these", "those", "there", "which", "what", "people",
	"one", "result", "chapter", "figure", "table", "example", "goal", "answer", "problem",
	"provider", "government", "firm", "firms", "market", "price", "cost", "output",
}
LEADING_STOPWORDS = {"a", "an", "the", "this", "that", "each", "every", "one", "its", "their"}
CLAUSE_STARTS = {"when", "if", "while", "because", "since", "there", "most", "some", "all", "many", "entries"}
CLAUSE_WORDS = {
	"whether", "can", "could", "would", "should", "will", "may", "must",
	"determine", "determines", "is", "are",
}
TITLE_SPLIT_RE = re.compile(r"\s*(?::|,|;|\band\b|\bvs\.?\b|\bversus\b|&|\(|\)|–|—)\s*", re.IGNORECASE)


# --- Data Classes -----------------------------------------------------------

@dataclass
class ConceptProfile:
	id: str
	title: str
	summary: str
	propositions: List[str]
	position: int  # median proposition index; document order hint
	definedTerms: Set[str] = field(default_factory=set)
	titleTerms: Set[str] = field(default_factory=set)
	normalizedText: str = ""


@dataclass
class CandidateEvidence:
	candidateId: str
	score: float
	sharedDefinedTerms: List[str] = field(default_factory=list)
	sharedTitleTerms: List[str] = field(default_factory=list)
	appearsEarlier: bool = False


@dataclass
class PrerequisiteEdge:
	prerequisiteId: str
	conceptId: str
	confidence: float
	reason: str
	evidence: List[str] = field(default_factory=list)

	def toDict(self) -> dict:
		return asdict(self)


@dataclass
class PrerequisiteReport:
	edges: List[PrerequisiteEdge] = field(default_factory=list)
	droppedForCycles: List[PrerequisiteEdge] = field(default_factory=list)
	droppedAsRedundant: List[PrerequisiteEdge] = field(default_factory=list)
	rejected: List[dict] = field(default_factory=list)  # invalid or low-confidence LLM picks
	errors: List[dict] = field(default_factory=list)  # targets whose LLM call failed
	candidatesByConcept: Dict[str, List[dict]] = field(default_factory=dict)

	def toDict(self) -> dict:
		return {
			"edges": [edge.toDict() for edge in self.edges],
			"droppedForCycles": [edge.toDict() for edge in self.droppedForCycles],
			"droppedAsRedundant": [edge.toDict() for edge in self.droppedAsRedundant],
			"rejected": self.rejected,
			"errors": self.errors,
			"candidatesByConcept": self.candidatesByConcept,
		}


# --- Main Class -------------------------------------------------------------

class PrerequisiteBuilder:
	"""
	Phase 3: infers "requires" edges between concepts.

	Strategy:
	  1. Deterministic evidence: terms each concept defines, and where other concepts use them
	  2. Shortlist candidates per target concept (evidence first, then nearby earlier concepts)
	  3. One LLM judgment per target concept, in parallel, restricted to the shortlist
	  4. Validate picks (known ids, confidence floor, per-concept cap)
	  5. Break cycles by dropping the weakest edge, then optionally remove redundant edges
	"""

	def __init__(
		self,
		llmClient=None,
		printLogging: bool = True,
		model: str = PREREQUISITE_MODEL,
		minConfidence: float = MIN_CONFIDENCE,
		maxCandidates: int = MAX_CANDIDATES,
		maxPrerequisites: int = MAX_PREREQUISITES,
		transitiveReduction: bool = False,
	):
		self.llm = llmClient
		self.printLogging = printLogging
		self.model = model
		self.minConfidence = minConfidence
		self.maxCandidates = maxCandidates
		self.maxPrerequisites = maxPrerequisites
		self.transitiveReduction = transitiveReduction
		self.profiles: Dict[str, ConceptProfile] = {}
		self.report = PrerequisiteReport()

	def log(self, msg: str):
		if self.printLogging:
			print(msg)

	# Infers prerequisites, writes them onto the concepts, and returns the report
	def buildPrerequisites(self, concepts: Any) -> PrerequisiteReport:
		self.report = PrerequisiteReport()
		self.profiles = buildProfiles(concepts)
		self.log(f"\n🔗 PREREQUISITES — {len(self.profiles)} concepts")

		shortlists = self.buildShortlists()
		proposed = self.judgeAll(shortlists)
		kept = self.breakCycles(proposed)
		if self.transitiveReduction:
			kept = self.reduceTransitive(kept)

		self.report.edges = sorted(
			kept,
			key=lambda e: (self.profiles[e.conceptId].position, self.profiles[e.prerequisiteId].position),
		)
		applyPrerequisites(concepts, self.report.edges, self.profiles)

		self.log(
			f"   Kept {len(self.report.edges)} edges, dropped {len(self.report.droppedForCycles)} for cycles, "
			f"{len(self.report.droppedAsRedundant)} as redundant, rejected {len(self.report.rejected)} picks, "
			f"{len(self.report.errors)} failed calls"
		)
		return self.report

	# Ranks candidate prerequisites for every concept without calling the LLM
	def buildShortlists(self) -> Dict[str, List[CandidateEvidence]]:
		if not self.profiles:
			return {}
		shortlists: Dict[str, List[CandidateEvidence]] = {}
		for targetId, target in self.profiles.items():
			scored = [
				scoreCandidate(candidate, target)
				for candidateId, candidate in self.profiles.items()
				if candidateId != targetId
			]
			shortlists[targetId] = self.selectCandidates(scored, target)
			self.report.candidatesByConcept[targetId] = [asdict(c) for c in shortlists[targetId]]
		return shortlists

	# Keeps evidence-backed candidates first, then fills with the nearest concepts (earlier preferred)
	def selectCandidates(
		self,
		scored: List[CandidateEvidence],
		target: ConceptProfile,
	) -> List[CandidateEvidence]:
		withEvidence = [c for c in scored if c.sharedDefinedTerms or c.sharedTitleTerms]
		withEvidence.sort(key=lambda c: (-c.score, self.profiles[c.candidateId].position))
		selected = withEvidence[:self.maxCandidates]

		chosenIds = {c.candidateId for c in selected}
		rest = [c for c in scored if c.candidateId not in chosenIds]
		rest.sort(key=lambda c: self.nearness(c, target))
		for candidate in rest:
			if len(selected) >= self.maxCandidates:
				break
			selected.append(candidate)
		return selected

	# Distance in propositions; later concepts pay a penalty since they are rarely prerequisites
	def nearness(self, candidate: CandidateEvidence, target: ConceptProfile) -> int:
		distance = abs(target.position - self.profiles[candidate.candidateId].position)
		return distance if candidate.appearsEarlier else distance + LATER_CANDIDATE_PENALTY

	# Runs one LLM judgment per target concept in parallel
	def judgeAll(self, shortlists: Dict[str, List[CandidateEvidence]]) -> List[PrerequisiteEdge]:
		if self.llm is None:
			from app.services.ingester.services.LLM import LLM
			self.llm = LLM(maxWorkers=30)

		futures = []
		for targetId, candidates in shortlists.items():
			if candidates:
				futures.append((targetId, self.llm.submit(self.judgeTarget, targetId, candidates)))

		edges: List[PrerequisiteEdge] = []
		for targetId, future in futures:
			try:
				edges.extend(future.result())
			except Exception as e:
				self.log(f"   ⚠️ Prerequisite call failed for {targetId}: {e}")
				self.report.errors.append({"conceptId": targetId, "error": f"<ERROR: {str(e)}>"})
		return edges

	# Asks the LLM which shortlisted candidates the target concept requires
	def judgeTarget(self, targetId: str, candidates: List[CandidateEvidence]) -> List[PrerequisiteEdge]:
		systemPrompt = PREREQUISITE_SYSTEM_PROMPT.replace("{max_prerequisites}", str(self.maxPrerequisites))
		userPrompt = self.formatUserPrompt(self.profiles[targetId], candidates)
		raw = self.llm.chat(
			messages=[
				{"role": "system", "content": systemPrompt},
				{"role": "user", "content": userPrompt},
			],
			model=self.model,
			response_format={"type": "json_object"},
		)
		data = json.loads(raw)
		return self.validatePicks(targetId, data.get("prerequisites", []), candidates)

	# Renders the target and its candidates into the user prompt
	def formatUserPrompt(self, target: ConceptProfile, candidates: List[CandidateEvidence]) -> str:
		propLines = [f"- {text}" for text in target.propositions[:MAX_PROMPT_PROPOSITIONS]]
		if len(target.propositions) > MAX_PROMPT_PROPOSITIONS:
			propLines.append(f"- ... and {len(target.propositions) - MAX_PROMPT_PROPOSITIONS} more")

		candidateBlocks = []
		for evidence in candidates:
			candidate = self.profiles[evidence.candidateId]
			lines = [
				f"ID: {candidate.id}",
				f"Title: {candidate.title}",
				f"Summary: {candidate.summary}",
				f"Position in document: {candidate.position}",
			]
			if candidate.definedTerms:
				lines.append(f"Defines: {', '.join(sorted(candidate.definedTerms)[:8])}")
			if evidence.sharedDefinedTerms:
				lines.append(f"Evidence: target uses terms defined here: {', '.join(evidence.sharedDefinedTerms)}")
			candidateBlocks.append("\n".join(lines))

		return PREREQUISITE_USER_PROMPT.format(
			target_id=target.id,
			target_title=target.title,
			target_summary=target.summary,
			target_position=target.position,
			target_propositions="\n".join(propLines),
			candidates="\n---\n".join(candidateBlocks),
		)

	# Turns raw LLM picks into edges, rejecting unknown ids and weak picks
	def validatePicks(
		self,
		targetId: str,
		picks: Any,
		candidates: List[CandidateEvidence],
	) -> List[PrerequisiteEdge]:
		evidenceById = {c.candidateId: c for c in candidates}
		accepted: List[PrerequisiteEdge] = []
		seen: Set[str] = set()
		if not isinstance(picks, list):
			self.report.rejected.append({"conceptId": targetId, "pick": picks, "why": "not a list"})
			return accepted

		for pick in picks:
			why = self.rejectReason(targetId, pick, evidenceById, seen)
			if why:
				self.report.rejected.append({"conceptId": targetId, "pick": pick, "why": why})
				continue
			prereqId = str(pick["id"]).strip()
			seen.add(prereqId)
			evidence = evidenceById[prereqId]
			accepted.append(PrerequisiteEdge(
				prerequisiteId=prereqId,
				conceptId=targetId,
				confidence=_toConfidence(pick.get("confidence")),
				reason=str(pick.get("reason", "")).strip(),
				evidence=[f"defines: {term}" for term in evidence.sharedDefinedTerms],
			))

		accepted.sort(key=lambda e: -e.confidence)
		for overflow in accepted[self.maxPrerequisites:]:
			self.report.rejected.append({"conceptId": targetId, "pick": overflow.toDict(), "why": "over cap"})
		return accepted[:self.maxPrerequisites]

	# Returns why a single LLM pick is unusable, or "" when it is fine
	def rejectReason(
		self,
		targetId: str,
		pick: Any,
		evidenceById: Dict[str, CandidateEvidence],
		seen: Set[str],
	) -> str:
		if not isinstance(pick, dict) or "id" not in pick:
			return "malformed pick"
		prereqId = str(pick["id"]).strip()
		if prereqId == targetId:
			return "self reference"
		if prereqId not in evidenceById:
			return "not in candidate list"
		if prereqId in seen:
			return "duplicate"
		if _toConfidence(pick.get("confidence")) < self.minConfidence:
			return "below confidence floor"
		return ""

	# Removes the weakest edge of each cycle until the graph is acyclic
	def breakCycles(self, edges: List[PrerequisiteEdge]) -> List[PrerequisiteEdge]:
		kept = list(edges)
		while True:
			cycle = _findCycle(self.profiles.keys(), kept)
			if not cycle:
				return kept
			cycleEdges = [
				edge for edge in kept
				if any(edge.prerequisiteId == a and edge.conceptId == b for a, b in zip(cycle, cycle[1:]))
			]
			weakest = min(cycleEdges, key=self.edgeStrength)
			kept.remove(weakest)
			self.report.droppedForCycles.append(weakest)
			self.log(f"   ✂️ Cycle broken: dropped {weakest.prerequisiteId} -> {weakest.conceptId}")

	# Orders edges for cycle breaking: confidence, then forward document order, then evidence
	def edgeStrength(self, edge: PrerequisiteEdge) -> Tuple[float, int, int]:
		forward = 1 if self.profiles[edge.prerequisiteId].position <= self.profiles[edge.conceptId].position else 0
		return (edge.confidence, forward, len(edge.evidence))

	# Drops A -> C when A is already reachable from C's other prerequisites
	def reduceTransitive(self, edges: List[PrerequisiteEdge]) -> List[PrerequisiteEdge]:
		kept: List[PrerequisiteEdge] = []
		for edge in edges:
			others = [e for e in edges if e is not edge]
			if _reachable(edge.prerequisiteId, edge.conceptId, others):
				self.report.droppedAsRedundant.append(edge)
			else:
				kept.append(edge)
		return kept

	# Copies confidence and reason from the report onto a built IngestionGraph
	def annotateGraph(self, graph) -> None:
		byPair = {(e.prerequisiteId, e.conceptId): e for e in self.report.edges}
		for graphEdge in graph.edges:
			edge = byPair.get((graphEdge.from_id, graphEdge.to_id))
			if edge is None:
				continue
			graphEdge.score = edge.confidence
			graphEdge.evidence = "llm_prerequisite_judge"
			if edge.reason:
				graphEdge.description = edge.reason


# --- Profile Helpers --------------------------------------------------------

# Builds term and position profiles for Concept objects or dicts
def buildProfiles(concepts: Any) -> Dict[str, ConceptProfile]:
	items = concepts.values() if isinstance(concepts, dict) else concepts
	profiles: Dict[str, ConceptProfile] = {}
	fallbackPosition = 0
	for item in items:
		conceptId = str(_field(item, "id", "")).strip()
		if not conceptId:
			continue
		propositions = [str(p) for p in (_field(item, "propositions", []) or [])]
		indices = [int(i) for i in (_field(item, "propositionIndices", []) or [])]
		title = str(_field(item, "title", "")).strip()
		profile = ConceptProfile(
			id=conceptId,
			title=title,
			summary=str(_field(item, "summary", "")).strip(),
			propositions=propositions,
			position=sorted(indices)[len(indices) // 2] if indices else 10_000 + fallbackPosition,
		)
		fallbackPosition += 1
		profile.definedTerms = extractDefinedTerms(propositions)
		profile.titleTerms = extractTitleTerms(title)
		profile.normalizedText = " " + normalizeText(" ".join(propositions)) + " "
		profiles[conceptId] = profile
	return profiles


# Finds terms a concept defines, e.g. "A free rider is ..." -> "free rider"
def extractDefinedTerms(propositions: List[str]) -> Set[str]:
	terms: Set[str] = set()
	for text in propositions:
		match = DEFINITION_RE.match(text.strip())
		if match and not EXAMPLE_RE.match(text[match.end():]):
			_addTerm(terms, match.group("term"))
		for called in CALLED_RE.finditer(text):
			_addTerm(terms, called.group("term"))
		for acronym in ACRONYM_RE.finditer(text):
			_addAcronym(terms, text[:acronym.start()], acronym.group("acronym"))
	return terms


# Splits a concept title into short noun phrases usable as weak evidence
def extractTitleTerms(title: str) -> Set[str]:
	terms: Set[str] = set()
	for part in TITLE_SPLIT_RE.split(title):
		_addTerm(terms, part, maxWords=4)
	return terms


# Scores how likely candidate is a prerequisite of target from shared terms and order
def scoreCandidate(candidate: ConceptProfile, target: ConceptProfile) -> CandidateEvidence:
	sharedDefined = sorted(
		term for term in candidate.definedTerms
		if term not in target.definedTerms and _mentions(target.normalizedText, term)
	)
	sharedTitle = sorted(
		term for term in candidate.titleTerms
		if term not in sharedDefined and _mentions(target.normalizedText, term)
	)
	appearsEarlier = candidate.position < target.position
	score = 2.0 * len(sharedDefined) + 0.5 * len(sharedTitle) + (0.3 if appearsEarlier else 0.0)
	return CandidateEvidence(
		candidateId=candidate.id,
		score=score,
		sharedDefinedTerms=sharedDefined,
		sharedTitleTerms=sharedTitle,
		appearsEarlier=appearsEarlier,
	)


def normalizeText(text: str) -> str:
	return SPACE_RE.sub(" ", NON_WORD_RE.sub(" ", text.lower())).strip()


# --- Graph Helpers ----------------------------------------------------------

# Writes kept prerequisite ids onto each concept, ordered by document position
def applyPrerequisites(concepts: Any, edges: List[PrerequisiteEdge], profiles: Dict[str, ConceptProfile]):
	byConcept: Dict[str, List[str]] = {}
	for edge in edges:
		byConcept.setdefault(edge.conceptId, []).append(edge.prerequisiteId)

	items = concepts.values() if isinstance(concepts, dict) else concepts
	for item in items:
		conceptId = str(_field(item, "id", "")).strip()
		prereqs = sorted(byConcept.get(conceptId, []), key=lambda pid: profiles[pid].position)
		if isinstance(item, dict):
			item["prerequisites"] = prereqs
		else:
			item.prerequisites = prereqs


def _findCycle(nodeIds, edges: List[PrerequisiteEdge]) -> List[str]:
	adjacency: Dict[str, List[str]] = {nodeId: [] for nodeId in nodeIds}
	for edge in edges:
		adjacency.setdefault(edge.prerequisiteId, []).append(edge.conceptId)
		adjacency.setdefault(edge.conceptId, [])

	state = {nodeId: 0 for nodeId in adjacency}  # 0 unseen, 1 on stack, 2 done
	stack: List[str] = []

	def visit(nodeId: str) -> List[str]:
		state[nodeId] = 1
		stack.append(nodeId)
		for neighbor in adjacency[nodeId]:
			if state[neighbor] == 1:
				return stack[stack.index(neighbor):] + [neighbor]
			if state[neighbor] == 0:
				cycle = visit(neighbor)
				if cycle:
					return cycle
		stack.pop()
		state[nodeId] = 2
		return []

	for nodeId in list(adjacency):
		if state[nodeId] == 0:
			cycle = visit(nodeId)
			if cycle:
				return cycle
	return []


def _reachable(start: str, goal: str, edges: List[PrerequisiteEdge]) -> bool:
	adjacency: Dict[str, List[str]] = {}
	for edge in edges:
		adjacency.setdefault(edge.prerequisiteId, []).append(edge.conceptId)
	frontier = [start]
	visited = {start}
	while frontier:
		nodeId = frontier.pop()
		for neighbor in adjacency.get(nodeId, []):
			if neighbor == goal:
				return True
			if neighbor not in visited:
				visited.add(neighbor)
				frontier.append(neighbor)
	return False


# --- Small Helpers ----------------------------------------------------------

def _field(item: Any, name: str, default: Any) -> Any:
	if isinstance(item, dict):
		return item.get(name, default)
	return getattr(item, name, default)


def _addTerm(
	terms: Set[str],
	raw: str,
	minLength: int = 3,
	maxWords: int = MAX_TERM_WORDS,
	isAcronym: bool = False,
):
	words = normalizeText(raw).split()
	while words and words[0] in LEADING_STOPWORDS:
		words = words[1:]
	while words and len(words[-1]) == 1:
		words = words[:-1]  # drop stray variable letters like "supply s"
	term = " ".join(words)
	if not term or len(term) < minLength or len(words) > maxWords or term in STOP_TERMS:
		return
	if not isAcronym and _looksLikeClauseOrNoise(words):
		return
	terms.add(term)


def _looksLikeClauseOrNoise(words: List[str]) -> bool:
	if words[0] in CLAUSE_STARTS or any(word in CLAUSE_WORDS for word in words):
		return True
	if any(ch.isdigit() for word in words for ch in word):
		return True
	return len(words) == 1 and len(words[0]) < MIN_SINGLE_WORD_LENGTH


# Adds "MEC" and its expansion, taking one preceding word per acronym letter
def _addAcronym(terms: Set[str], textBefore: str, acronym: str):
	letters = sum(1 for ch in acronym if ch.isalpha())
	words = normalizeText(textBefore).split()
	if letters < 2 or len(words) < letters:
		return
	expansion = words[-letters:]
	if [w[0] for w in expansion] != [ch for ch in acronym.lower() if ch.isalpha()]:
		return  # expansion must spell the acronym
	_addTerm(terms, " ".join(expansion))
	_addTerm(terms, acronym, minLength=2, isAcronym=True)


def _mentions(normalizedText: str, term: str) -> bool:
	variants = [term, term + "s", term + "es"]
	if term.endswith("y"):
		variants.append(term[:-1] + "ies")
	for variant in variants:
		if f" {variant} " in normalizedText:
			return True
	return False


def _toConfidence(value: Any) -> float:
	try:
		return max(0.0, min(1.0, float(value)))
	except (TypeError, ValueError):
		return 0.0
