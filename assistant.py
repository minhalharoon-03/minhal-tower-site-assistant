"""Read-only assistant for the fictional Module 8 workshop."""
import csv
import json
import os
import re
import sys
from collections import Counter
import subprocess
from pathlib import Path

if sys.platform != "emscripten":
    import faiss
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer

APP_DIRECTORY = Path(__file__).resolve().parent
ROOT = APP_DIRECTORY / "workshop"
MANUALS = ("equipment_manual.txt", "safety_escalation_sop.txt", "troubleshooting_guide.txt")


def workshop_file(relative_path):
    """Read the original folder structure or a flattened GitHub web upload."""
    relative_path = Path(relative_path)
    nested = ROOT / relative_path
    if nested.is_file():
        return nested
    return APP_DIRECTORY / relative_path.name
MODEL = r"(?:NS-200|NS-220|GL-100)"
WARNING = r"[A-Z]-\d{2}"
SITE = r"[A-Z]{3}-\d{3}"
SECTION = r"(?:EM|TG|SOP)-\d{2}"


def csv_rows(path):
    with workshop_file(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def matches(pattern, text):
    return list(dict.fromkeys(re.findall(r"\b" + pattern + r"\b", text.upper())))


class Workshop:
    def __init__(self, settings=None):
        self.settings = os.environ if settings is None else settings
        self.sites = {r["site_id"]: r for r in csv_rows("data/site_register.csv")}
        self.incidents = csv_rows("data/incident_history.csv")
        catalogue = json.loads(workshop_file("data/artifact_catalogue.json").read_text(encoding="utf-8"))
        self.artifacts = {a["artifact_id"]: a for a in catalogue}
        self.sections = {}
        for name in MANUALS:
            path = workshop_file(Path("knowledge_base") / name)
            for block in re.split(r"(?m)^(?=" + SECTION + r" \|)", path.read_text())[1:]:
                section = block.split(" ", 1)[0]
                self.sections[section] = {"id": section, "chunk": section + ".1",
                                          "source": path.name, "text": block.strip()}
        corpus = [row["text"] for row in self.sections.values()]
        self.ids = list(self.sections)
        if sys.platform == "emscripten":
            browser = json.loads((ROOT / "browser_index.json").read_text())
            self.weights = browser["weights"]
            self.vectors = browser["vectors"]
            self.ocr = browser["ocr"]
            return
        self.encoder = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2))
        matrix = self.encoder.fit_transform(corpus).toarray().astype("float32")
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
        self.bm25 = BM25Okapi([tokenize(text) for text in corpus])

    def retrieve(self, query, k=4, advanced=True):
        if sys.platform == "emscripten":
            terms = tokenize(query)
            features = terms + [" ".join(pair) for pair in zip(terms, terms[1:])]
            vector = {word: count * self.weights[word] for word, count in Counter(features).items()
                      if word in self.weights}
            model, code = set(matches(MODEL, query)), set(matches(WARNING, query))
            scored = []
            for identifier, reference in zip(self.ids, self.vectors):
                similarity = sum(weight * reference.get(word, 0) for word, weight in vector.items())
                if similarity > 0:
                    text = self.sections[identifier]["text"]
                    exact = len(model & set(matches(MODEL, text))) + len(code & set(matches(WARNING, text)))
                    scored.append((identifier, exact if advanced else 0, similarity))
            return [identifier for identifier, _, _ in sorted(
                scored, key=lambda row: (row[1], row[2]), reverse=True)[:k]]
        encoded = self.encoder.transform([query]).toarray().astype("float32")
        scores, indices = self.index.search(encoded, len(self.ids))
        vector = [int(i) for s, i in zip(scores[0], indices[0]) if s > 0]
        if not advanced:
            return [self.ids[i] for i in vector[:k]]
        lexical = [(i, s) for i, s in enumerate(self.bm25.get_scores(tokenize(query))) if s > 0]
        lexical.sort(key=lambda pair: -pair[1])
        combined = {}
        for ranking in (vector, [i for i, _ in lexical]):
            for pos, idx in enumerate(ranking, 1):
                combined[idx] = combined.get(idx, 0) + 1 / (30 + pos)
        models, codes = set(matches(MODEL, query)), set(matches(WARNING, query))

        def score(idx):
            content = self.sections[self.ids[idx]]["text"]
            exact = len(models & set(matches(MODEL, content))) + len(codes & set(matches(WARNING, content)))
            return exact * .013 + combined[idx]

        return [self.ids[idx] for idx in sorted(combined, key=score, reverse=True)[:k]]

    def artifact(self, identifier):
        info = self.artifacts.get(identifier)
        if not info:
            raise ValueError("Choose an artifact from the supplied catalogue.")
        relative_path = Path(info["file_path"])
        if relative_path.is_absolute() or ".." in relative_path.parts or relative_path.parts[:1] != ("images",):
            raise ValueError("Invalid workshop image path.")
        path = workshop_file(relative_path).resolve()
        if not path.is_relative_to(APP_DIRECTORY) or not path.is_file():
            raise ValueError("The path does not point to a supplied image.")
        return info, path

    def read_panel(self, identifier):
        info, path = self.artifact(identifier)
        if info["category"] != "field_panel":
            raise ValueError("Choose a field panel.")
        if sys.platform == "emscripten":
            return self.ocr[identifier]
        raw = subprocess.check_output(["tesseract", str(path), "stdout", "--psm", "11"],
                                      text=True, stderr=subprocess.DEVNULL)
        normalized = raw.upper().replace("/", "")
        model = next(iter(matches(MODEL, normalized)), "")
        code = next(iter(matches(WARNING, normalized)), "")
        visible = re.search(r"(TEMP|HUMIDITY|SUPPLY|COOLING):[ \t]*([^\n]*)", normalized)
        reading = visible[2].strip() if visible else ""
        return {"id": identifier, "model": model, "code": code, "reading": reading,
                "advisory": bool(re.search(r"A[DV][DV]ISORY", normalized)),
                "site": info["site_id"]}

    def history(self, site, model, code):
        return [item for item in self.incidents
                if item["site_id"] == site and item["equipment_model"] == model
                and item["warning_code"] == code]

    def plan(self, question):
        """Use at most one optional API request to select evidence types."""
        provider = self.settings.get("TOWER_PROVIDER", "local").strip().lower()
        providers = {
            "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
            "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1", "gpt-4.1-mini"),
        }
        if provider not in providers:
            return set()
        key_name, base_url, default_model = providers[provider]
        key = self.settings.get(key_name, "").strip()
        if not key:
            return set()
        from openai import OpenAI, OpenAIError

        tool = {
            "type": "function",
            "function": {
                "name": "request_evidence",
                "description": "Select evidence that is directly relevant to the user's question.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kinds": {"type": "array", "items": {
                            "type": "string", "enum": ["manual", "diagram", "history"]
                        }}
                    },
                    "required": ["kinds"],
                    "additionalProperties": False,
                },
            },
        }
        try:
            with OpenAI(api_key=key, base_url=base_url, timeout=10, max_retries=0) as client:
                result = client.chat.completions.create(
                    model=self.settings.get("TOWER_MODEL") or default_model,
                    messages=[
                        {"role": "system", "content": "Use the tool only to select relevant evidence. "
                         "Select diagram for a reference layout and history for past incidents. "
                         "Otherwise select manual. Do not answer the question."},
                        {"role": "user", "content": question},
                    ],
                    tools=[tool],
                    tool_choice={"type":"function","function":{"name":"request_evidence"}},
                    max_completion_tokens=200,
                    temperature=0,
                )
            requested = set()
            for call in (result.choices[0].message.tool_calls or [])[:3]:
                if call.function.name == "request_evidence":
                    kinds = json.loads(call.function.arguments).get("kinds", [])
                    if isinstance(kinds, list):
                        requested.update(kind for kind in kinds if isinstance(kind, str))
            return requested & {"manual", "diagram", "history"}
        except (OpenAIError, ValueError, AttributeError, IndexError):
            return set()

    def answer(self, question, site="", panel=""):
        trace, output, citations = [], [], []
        diagram = None

        def add_section(identifier, include_text=True):
            row = self.sections[identifier]
            citations.append(identifier)
            trace.append({"tool": "knowledge_search", "section": identifier,
                          "chunk": row["chunk"], "source": row["source"]})
            if include_text:
                text = row["text"].split("\n", 1)[1]
                output.append(f"{text} [{identifier}, {row['chunk']}]")

        def result():
            return {"answer": "\n\n".join(output), "citations": list(dict.fromkeys(citations)),
                    "trace": trace, "diagram": diagram}

        q = question.lower()
        if re.search(r"\b(smok(e|ing)|fire|arcing|burning smell)\b", q):
            add_section("SOP-03")
            return result()
        if re.search(r"\b(bypass|defeat|disable|silence|reset|override|open|short|jumper)\b", q):
            output.append("Refer the equipment action to authorized personnel through the NOC.")
            add_section("SOP-05", False)
            output.append("The workshop assistant can document visible evidence and recommend escalation. [SOP-05]")
            return result()
        if re.search(r"\b(live|right now|currently|current|real.time)\b", q) and not panel:
            add_section("SOP-08")
            add_section("EM-09", False)
            return result()
        intent = self.plan(question)
        site = site.strip().upper() or next(iter(matches(SITE, question)), "")
        if site and site not in self.sites:
            output.append(f"{site} is absent from the supplied site register. Please verify the site ID.")
            return result()
        register = self.sites.get(site)
        if register:
            trace.append({"tool": "site_lookup", "id": site, "model": register["equipment_model"]})
        models, codes = matches(MODEL, question), matches(WARNING, question)
        model = models[0] if len(models) == 1 else register["equipment_model"] if register else ""
        conflict = False
        if panel:
            try:
                observation = self.read_panel(panel)
            except (ValueError, FileNotFoundError, subprocess.CalledProcessError):
                output.append("The workshop panel could not be read. Please supply a readable panel ID or warning code.")
                return result()
            info, _ = self.artifact(panel)
            trace.append({"tool": "image_analysis", **observation})
            citations.append(panel)
            reading = observation["reading"] or "unavailable"
            output.append(f"Field capture {panel} shows model {observation['model'] or 'unreadable'}, "
                          f"warning {observation['code'] or 'unreadable'}, and display reading {reading}."
                          + (" An advisory indicator is visible." if observation["advisory"] else ""))
            if observation["code"]:
                codes = list(dict.fromkeys([observation["code"], *codes]))
            panel_model = observation["model"]
            if register and (panel_model and panel_model != register["equipment_model"] or
                             observation["site"] and observation["site"] != site):
                citations.append(site)
                output.append(f"Please verify the installation. The register for {site} records "
                              f"{register['equipment_model']}; the supplied capture shows "
                              f"{panel_model or 'an unreadable model'} and is labelled {observation['site']}.")
                add_section("TG-08", False)
                conflict = True
            model = panel_model or model
            if re.search(r"what warning and reading|what .*visible", q) and not conflict:
                return result()
        if model and ("diagram" in intent or re.search(r"\b(where|layout|diagram)\b", q)):
            diagram = next((a["artifact_id"] for a in self.artifacts.values()
                            if a["equipment_model"] == model and a["category"] == "reference_diagram"), None)
            if diagram:
                self.artifact(diagram)
                citations.append(diagram)
                trace.append({"tool": "artifact_retrieval", "id": diagram})
                trace.append({"tool": "image_analysis", "id": diagram, "kind": "labelled reference"})
                add_section("TG-07")
                return result()
        wants_history = ("history" in intent or
                         bool(re.search(r"\b(before|ever|history|occurred|happened|recurrence|historical)\b", q)))
        wants_action = bool(re.search(r"\b(procedure|follow|should|steps|escalat\w*)\b", q))
        history_only = wants_history and not wants_action and "mean" not in q
        if codes and not model:
            output.append("Please confirm the equipment model. Workshop controllers may reuse warning codes. [EM-01]")
            add_section("EM-01", False)
            return result()
        if model and codes and not history_only:
            for code in codes:
                ranked = self.retrieve(f"{model} {code} warning interpretation")
                definitions = [sid for sid in ranked if sid.startswith("EM-") and
                               self.sections[sid]["text"].splitlines()[0].startswith(f"{sid} | {model} {code}:")]
                if definitions:
                    if conflict:
                        output.append("The following meaning applies conditionally to the photographed model.")
                    add_section(definitions[0])
                else:
                    output.append(f"The approved references do not define {code} for {model}.")
                if (wants_action or code in {"A-71", "H-08"}) and definitions and not conflict:
                    guide = next((sid for sid, row in self.sections.items() if sid.startswith("TG-")
                                  and model in row["text"].splitlines()[0]
                                  and code in row["text"].splitlines()[0]), None)
                    if guide:
                        add_section(guide)
                    add_section("SOP-06" if model == "GL-100" else "SOP-04", False)
        if wants_history and not conflict:
            if not (register and model and codes):
                output.append("Please supply the registered site and warning code for the historical lookup.")
            else:
                add_section("TG-06", False)
                for code in codes:
                    history = self.history(site, model, code)
                    trace.append({"tool":"site_history", "site":site, "model":model, "code":code,
                                  "ids":[row["incident_id"] for row in history]})
                    if not history:
                        citations.append(site)
                        output.append(f"No matching {model} {code} record at {site} in the supplied history. [TG-06]")
                    for row in history:
                        identifier = row["incident_id"]
                        citations.append(identifier)
                        output.append(f"{identifier} · {row['observed_date']} · {row['status']}. "
                                      f"{row['recorded_finding']} Historical finding only.")
        if not output:
            output.append("Please provide the model and warning code, or choose a supplied panel image.")
            add_section("TG-01", False)
        return result()
