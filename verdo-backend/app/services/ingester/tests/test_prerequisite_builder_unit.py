import json
import re
import sys
from concurrent.futures import Future
from pathlib import Path

# --- Setup --------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve()
for _ in range(8):
	if (PROJECT_ROOT / "app").exists():
		break
	PROJECT_ROOT = PROJECT_ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))

from app.services.ingester.services.ConceptBuilder import Concept
from app.services.ingester.services.ingestion_graph import buildGraph
from app.services.ingester.services.PrerequisiteBuilder import (
	PrerequisiteBuilder,
	buildProfiles,
	extractDefinedTerms,
)

# --- Fakes --------------------------------------------------------------

TARGET_ID_RE = re.compile(r"TARGET\nID: (\S+)")


class FakeLLM:
	# answers maps target concept id -> list of picks, or an Exception to raise
	def __init__(self, answers):
		self.answers = answers
		self.prompts = {}

	def submit(self, func, *args, **kwargs):
		future = Future()
		try:
			future.set_result(func(*args, **kwargs))
		except Exception as e:
			future.set_exception(e)
		return future

	def chat(self, messages, model, **options):
		userPrompt = messages[-1]["content"]
		targetId = TARGET_ID_RE.search(userPrompt).group(1)
		self.prompts[targetId] = userPrompt
		answer = self.answers.get(targetId, [])
		if isinstance(answer, Exception):
			raise answer
		return json.dumps({"prerequisites": answer})


def pick(conceptId, confidence=0.9, reason="needed"):
	return {"id": conceptId, "confidence": confidence, "reason": reason}


def sampleConcepts():
	return [
		Concept(
			id="c_ext",
			title="Externalities",
			summary="Defines externalities and marginal external cost.",
			propositions=[
				"Externalities are effects of production not reflected in the market price.",
				"The marginal external cost (MEC) is the cost imposed on third parties by one more unit.",
			],
			propositionIndices=[0, 1],
		),
		Concept(
			id="c_fee",
			title="Emissions Fees",
			summary="Explains emissions fees.",
			propositions=[
				"An emissions fee is a charge levied on each unit of emissions.",
				"The efficient fee equals the MEC at the efficient level of emissions.",
			],
			propositionIndices=[2, 3],
		),
		Concept(
			id="c_permit",
			title="Tradable Permits",
			summary="Compares permits with an emissions fee.",
			propositions=[
				"A transferable emissions permit allows a firm to emit a fixed amount.",
				"Unlike an emissions fee, permits fix the quantity of emissions.",
				"National parks are examples of these goods.",
			],
			propositionIndices=[4, 5, 6],
		),
	]


# --- Term Evidence ------------------------------------------------------

def testDefinedTermsAndAcronyms():
	terms = extractDefinedTerms(sampleConcepts()[0].propositions)
	assert "externalities" in terms
	assert "marginal external cost" in terms
	assert "mec" in terms


def testExampleSentencesAreNotDefinitions():
	terms = extractDefinedTerms(["National parks are examples of these goods."])
	assert "national parks" not in terms


def testShortlistRanksTheDefinerFirst():
	builder = PrerequisiteBuilder(llmClient=FakeLLM({}), printLogging=False)
	builder.profiles = buildProfiles(sampleConcepts())
	shortlists = builder.buildShortlists()
	feeCandidates = shortlists["c_fee"]
	assert feeCandidates[0].candidateId == "c_ext"
	assert "mec" in feeCandidates[0].sharedDefinedTerms
	permitCandidates = shortlists["c_permit"]
	assert permitCandidates[0].candidateId == "c_fee"
	assert "emissions fee" in permitCandidates[0].sharedDefinedTerms


# --- LLM Validation -----------------------------------------------------

def testValidPicksBecomeEdgesAndLandOnConcepts():
	concepts = sampleConcepts()
	llm = FakeLLM({"c_fee": [pick("c_ext")], "c_permit": [pick("c_fee", 0.8)]})
	report = PrerequisiteBuilder(llmClient=llm, printLogging=False).buildPrerequisites(concepts)

	pairs = {(e.prerequisiteId, e.conceptId) for e in report.edges}
	assert pairs == {("c_ext", "c_fee"), ("c_fee", "c_permit")}
	byId = {c.id: c for c in concepts}
	assert byId["c_fee"].prerequisites == ["c_ext"]
	assert byId["c_permit"].prerequisites == ["c_fee"]
	assert "Evidence: target uses terms defined here" in llm.prompts["c_fee"]

	graph = buildGraph(concepts, strict=True)
	assert graph.topologicalOrder() == ["c_ext", "c_fee", "c_permit"]


def testBadPicksAreRejected():
	concepts = sampleConcepts()
	llm = FakeLLM({
		"c_fee": [
			pick("c_fee"),  # self reference
			pick("c_missing"),  # hallucinated id
			pick("c_ext", 0.3),  # too weak
			"not a dict",
		],
	})
	builder = PrerequisiteBuilder(llmClient=llm, printLogging=False)
	report = builder.buildPrerequisites(concepts)
	assert report.edges == []
	reasons = sorted(r["why"] for r in report.rejected)
	assert reasons == ["below confidence floor", "malformed pick", "not in candidate list", "self reference"]


def testPerConceptCapKeepsStrongest():
	concepts = sampleConcepts()
	llm = FakeLLM({"c_permit": [pick("c_ext", 0.7), pick("c_fee", 0.95)]})
	builder = PrerequisiteBuilder(llmClient=llm, printLogging=False, maxPrerequisites=1)
	report = builder.buildPrerequisites(concepts)
	assert [(e.prerequisiteId, e.conceptId) for e in report.edges] == [("c_fee", "c_permit")]


def testFailedCallIsReportedNotSwallowed():
	concepts = sampleConcepts()
	llm = FakeLLM({"c_fee": RuntimeError("rate limited"), "c_permit": [pick("c_fee")]})
	report = PrerequisiteBuilder(llmClient=llm, printLogging=False).buildPrerequisites(concepts)
	assert report.errors[0]["conceptId"] == "c_fee"
	assert "rate limited" in report.errors[0]["error"]
	assert [(e.prerequisiteId, e.conceptId) for e in report.edges] == [("c_fee", "c_permit")]


# --- Graph Shape --------------------------------------------------------

def testCycleDropsTheWeakestEdge():
	concepts = sampleConcepts()
	llm = FakeLLM({
		"c_fee": [pick("c_ext", 0.95)],
		"c_permit": [pick("c_fee", 0.9)],
		"c_ext": [pick("c_permit", 0.65)],  # backward and weakest
	})
	report = PrerequisiteBuilder(llmClient=llm, printLogging=False).buildPrerequisites(concepts)
	dropped = [(e.prerequisiteId, e.conceptId) for e in report.droppedForCycles]
	assert dropped == [("c_permit", "c_ext")]
	buildGraph(concepts, strict=True).topologicalOrder()  # must not raise


def testCycleTieBreaksAgainstBackwardEdge():
	concepts = sampleConcepts()
	llm = FakeLLM({"c_fee": [pick("c_ext", 0.8)], "c_ext": [pick("c_fee", 0.8)]})
	report = PrerequisiteBuilder(llmClient=llm, printLogging=False).buildPrerequisites(concepts)
	assert [(e.prerequisiteId, e.conceptId) for e in report.droppedForCycles] == [("c_fee", "c_ext")]


def testTransitiveReductionIsOptional():
	answers = {
		"c_fee": [pick("c_ext")],
		"c_permit": [pick("c_fee"), pick("c_ext", 0.7)],
	}
	keepAll = PrerequisiteBuilder(llmClient=FakeLLM(answers), printLogging=False)
	assert len(keepAll.buildPrerequisites(sampleConcepts()).edges) == 3

	reducer = PrerequisiteBuilder(llmClient=FakeLLM(answers), printLogging=False, transitiveReduction=True)
	report = reducer.buildPrerequisites(sampleConcepts())
	assert [(e.prerequisiteId, e.conceptId) for e in report.droppedAsRedundant] == [("c_ext", "c_permit")]
	assert len(report.edges) == 2


def testAnnotateGraphCarriesConfidenceAndReason():
	concepts = sampleConcepts()
	llm = FakeLLM({"c_fee": [pick("c_ext", 0.9, "The fee is set equal to MEC.")]})
	builder = PrerequisiteBuilder(llmClient=llm, printLogging=False)
	builder.buildPrerequisites(concepts)
	graph = buildGraph(concepts, strict=True)
	builder.annotateGraph(graph)
	edge = graph.edges[0]
	assert edge.score == 0.9
	assert edge.description == "The fee is set equal to MEC."


def testWorksOnDictConceptsFromJson():
	concepts = [c.toDict() for c in sampleConcepts()]
	llm = FakeLLM({"c_fee": [pick("c_ext")]})
	PrerequisiteBuilder(llmClient=llm, printLogging=False).buildPrerequisites(concepts)
	assert concepts[1]["prerequisites"] == ["c_ext"]
	assert concepts[0]["prerequisites"] == []
