import argparse
import json
import sys
from pathlib import Path

# --- Setup --------------------------------------------------------------

# Resolve project root (expects 'app' dir present up the tree)
PROJECT_ROOT = Path(__file__).resolve()
for _ in range(8):
	if (PROJECT_ROOT / "app").exists():
		break
	PROJECT_ROOT = PROJECT_ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))

try:
	from dotenv import load_dotenv
	load_dotenv(PROJECT_ROOT / "app" / "services" / ".env")
except Exception:
	pass

from app.services.ingester.services.ingestion_graph import buildGraph
from app.services.ingester.services.PrerequisiteBuilder import PrerequisiteBuilder

# --- Constants ----------------------------------------------------------

DEFAULT_INPUT = PROJECT_ROOT / "out" / "Module7_concepts_v2.json"


# --- Main ---------------------------------------------------------------

# Runs Phase 3 on an existing concepts file, so earlier stages need not rerun
def main():
	args = parseArgs()
	inputPath = Path(args.input)
	data = json.loads(inputPath.read_text(encoding="utf-8"))
	concepts = data["concepts"] if isinstance(data, dict) else data
	for concept in concepts:
		concept["prerequisites"] = []  # start clean; Phase 3 owns this field

	builder = PrerequisiteBuilder(
		printLogging=True,
		model=args.model,
		minConfidence=args.min_confidence,
		transitiveReduction=args.transitive_reduction,
	)

	if args.dry_run:
		printDryRun(builder, concepts)
		return

	report = builder.buildPrerequisites(concepts)
	graph = buildGraph(concepts, strict=True, autoDropCycleEdges=False)
	builder.annotateGraph(graph)
	order = graph.topologicalOrder()
	printLearningOrder(concepts, order, report)

	stem = inputPath.stem.replace("_concepts_v2", "")
	outDir = inputPath.parent
	outputPath = Path(args.out) if args.out else outDir / f"{stem}_concepts_v3.json"
	output = {
		"stats": data.get("stats", {}) if isinstance(data, dict) else {},
		"concepts": concepts,
		"graph": {
			"nodes": [vars(node) for node in graph.nodes.values()],
			"edges": [vars(edge) for edge in graph.edges],
			"topologicalOrder": order,
		},
		"prerequisiteReport": report.toDict(),
	}
	outputPath.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
	writeGraphviz(graph, outDir / f"{stem}_concept_graph_v3.dot")
	print(f"\n💾 Saved {outputPath}")


def parseArgs():
	parser = argparse.ArgumentParser(description="Phase 3: infer concept prerequisites")
	parser.add_argument("--input", default=str(DEFAULT_INPUT))
	parser.add_argument("--out", default="")
	parser.add_argument("--model", default="gpt-5-mini")
	parser.add_argument("--min-confidence", type=float, default=0.6)
	parser.add_argument("--transitive-reduction", action="store_true")
	parser.add_argument(
		"--dry-run",
		action="store_true",
		help="Show defined terms and candidate shortlists without calling the LLM",
	)
	return parser.parse_args()


# --- Helpers ------------------------------------------------------------

# Prints the deterministic evidence the LLM would see, with no API calls
def printDryRun(builder: PrerequisiteBuilder, concepts):
	from app.services.ingester.services.PrerequisiteBuilder import buildProfiles

	builder.profiles = buildProfiles(concepts)
	shortlists = builder.buildShortlists()
	ordered = sorted(builder.profiles.values(), key=lambda p: p.position)
	for profile in ordered:
		print(f"\n🔹 [{profile.position}] {profile.title} ({profile.id})")
		print(f"   Defines: {', '.join(sorted(profile.definedTerms)) or '-'}")
		for evidence in shortlists[profile.id][:5]:
			candidate = builder.profiles[evidence.candidateId]
			terms = ", ".join(evidence.sharedDefinedTerms) or "-"
			print(f"   ← {evidence.score:.1f}  {candidate.title}  [uses: {terms}]")


def printLearningOrder(concepts, order, report):
	byId = {concept["id"]: concept for concept in concepts}
	print("\n📚 Learning order:")
	for step, conceptId in enumerate(order, start=1):
		concept = byId[conceptId]
		prereqs = ", ".join(byId[p]["title"] for p in concept["prerequisites"]) or "none"
		print(f"   {step:>2}. {concept['title']}  (needs: {prereqs})")
	if report.errors:
		print(f"\n⚠️ {len(report.errors)} concepts had failed LLM calls and got no prerequisites")


def writeGraphviz(graph, path: Path):
	lines = ["digraph ConceptGraph {", '  rankdir="LR";', "  node [shape=box, fontsize=10];"]
	for nodeId, node in graph.nodes.items():
		title = node.data.get("title", "").replace('"', "'") if isinstance(node.data, dict) else ""
		lines.append(f'  "{nodeId}" [label="{title}\\n{nodeId}"];')
	for edge in graph.edges:
		label = f"{edge.score:.2f}" if edge.score is not None else edge.type
		lines.append(f'  "{edge.from_id}" -> "{edge.to_id}" [label="{label}", fontsize=9];')
	lines.append("}")
	path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
	main()
