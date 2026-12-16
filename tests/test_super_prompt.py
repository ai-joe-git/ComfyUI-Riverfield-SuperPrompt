"""Pure-Python tests for the Super Prompt nodes. No ComfyUI required."""
import importlib.util
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("riverfield_super_prompt", ROOT / "__init__.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"cannot load node module from {ROOT}")
node = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = node
_spec.loader.exec_module(node)

ENVELOPE = """<<<PREPEND>>>
S1: Ada, red coat, low alto. S2: Bo, shaved head, dry tenor. Rain-soaked pier.
<<<PROMPTS>>>
<<<CLIP>>>
[Shot 1] 00:00.000 Wide on the pier. <d>[S1] "We are late."</d> Camera pushes in.
[Shot 2] 00:04.000 S1 turns away as the lamp gutters.
<<<CLIP>>>
[Shot 1] 00:00.000 Close on S2. <d>[S2] "No, we are exactly on time."</d>
<<<APPEND>>>
overall_soundscape: wind, rigging creak, distant buoy.
non_diegetic_music: single low cello, no percussion.
<<<END>>>"""


def parse(raw, segments=2):
    return node.RiverfieldEpisodeJSON().parse(raw, segments)


class RequestTests(unittest.TestCase):
    def test_roundtrip(self):
        (request,) = node.RiverfieldEpisodeRequest().request("A pier at night.", 26, 8192)
        self.assertEqual(json.loads(request), {"brief": "A pier at night.", "episode_seconds": 26, "max_output_tokens": 8192})

    def test_blank_brief_rejected(self):
        with self.assertRaises(ValueError):
            node.RiverfieldEpisodeRequest().request("   \n ", 26, 8192)

    def test_ranges(self):
        with self.assertRaises(ValueError):
            node.RiverfieldEpisodeRequest().request("x", 2, 8192)
        with self.assertRaises(ValueError):
            node.RiverfieldEpisodeRequest().request("x", 26, 256)


class InstructionsTests(unittest.TestCase):
    def request(self, seconds):
        return json.dumps({"brief": "A pier at night.", "episode_seconds": seconds, "max_output_tokens": 4096})

    def test_segments_round_up(self):
        prepare = node.RiverfieldEpisodeInstructions().prepare
        system, prompt, max_length, segments = prepare(self.request(26), "GUIDE", 312, False)
        self.assertEqual((max_length, segments), (4096, 2))
        self.assertIn("Exactly 2 clips", prompt)
        self.assertIn("13.000 seconds", prompt)
        self.assertIn("integrated_multimodal_description", system)
        self.assertNotIn("REF2VA", system)
        self.assertIn("GUIDE", system)

    def test_partial_last_clip(self):
        _, prompt, _, segments = node.RiverfieldEpisodeInstructions().prepare(self.request(26), "G", 240, True)
        self.assertEqual(segments, 3)
        self.assertIn("at approximately 6.000 seconds", prompt)

    def test_bad_frame_count(self):
        with self.assertRaises(ValueError):
            node.RiverfieldEpisodeInstructions().prepare(self.request(26), "G", 0, False)


class EnvelopeTests(unittest.TestCase):
    def test_full_envelope(self):
        prepend, prompts, append = parse(ENVELOPE)
        self.assertTrue(prepend.startswith("S1: Ada"))
        self.assertEqual(append.count("overall_soundscape"), 1)
        clips = prompts.split("\n")
        self.assertEqual(len(clips), 2)
        self.assertTrue(all(c.startswith("[Shot 1]") for c in clips))
        self.assertIn('"We are late."', clips[0])

    def test_clip_lines_are_flattened(self):
        _, prompts, _ = parse(ENVELOPE)
        self.assertNotIn("\n[Shot 2]", prompts.replace("\n[Shot 1]", ""))
        self.assertIn("[Shot 1] 00:00.000 Wide on the pier.", prompts)
        self.assertIn("[Shot 2] 00:04.000 S1 turns away", prompts.split("\n")[0])

    def test_nested_quotes_survive(self):
        raw = ENVELOPE.replace('"We are late."', '"He said \\"go\\" twice."')
        _, prompts, _ = parse(raw)
        self.assertIn('\\"go\\"', prompts)

    def test_missing_clip_markers(self):
        raw = """<<<PREPEND>>>
p
<<<PROMPTS>>>
[Shot 1] 00:00.000 one
[Shot 2] 00:03.000 two
[Shot 1] 00:00.000 three
<<<APPEND>>>
a
<<<END>>>"""
        prepend, prompts, append = parse(raw)
        self.assertEqual((prepend, append), ("p", "a"))
        self.assertEqual(len(prompts.split("\n")), 2)

    def test_fenced_and_reasoning(self):
        raw = "```text\n" + ENVELOPE + "\n```"
        self.assertEqual(parse(raw)[0], parse(ENVELOPE)[0])
        raw = chr(60) + "think" + chr(62) + "planning..." + chr(60) + "/think" + chr(62) + "\n" + ENVELOPE
        self.assertEqual(parse(raw)[0], parse(ENVELOPE)[0])

    def test_legacy_json(self):
        raw = json.dumps({"prepend": "p", "prompts": ["[Shot 1] 00:00.000 a"], "append": "a"})
        self.assertEqual(parse(raw, 1), ("p", "[Shot 1] 00:00.000 a", "a"))

    def test_wrong_clip_count(self):
        with self.assertRaises(ValueError):
            parse(ENVELOPE, 3)

    def test_clip_must_start_with_shot_one(self):
        with self.assertRaises(ValueError):
            parse(ENVELOPE.replace("[Shot 1] 00:00.000 Close on S2", "[Shot 2] 00:00.000 Close on S2"))

    def test_text_outside_envelope(self):
        with self.assertRaises(ValueError):
            parse("Here is your plan.\n" + ENVELOPE)
        with self.assertRaises(ValueError):
            parse(ENVELOPE + "\nHope this helps!")

    def test_missing_append(self):
        with self.assertRaises(ValueError):
            parse(ENVELOPE.replace("a single low cello", ""))
            parse(ENVELOPE.replace("<<<APPEND>>>\noverall_soundscape: wind, rigging creak, distant buoy.\nnon_diegetic_music: single low cello, no percussion.\n", "<<<APPEND>>>\n\n"))

    def test_empty_clip(self):
        with self.assertRaises(ValueError):
            parse(ENVELOPE.replace("[Shot 1] 00:00.000 Close on S2. <d>[S2] \"No, we are exactly on time.\"</d>", ""))


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.node = node.RiverfieldPromptPriority()

    def test_routes_selected_branch(self):
        self.assertEqual(self.node.route([False], legacy=["manual"], production=["gen"]), (["manual"],))
        self.assertEqual(self.node.route([True], legacy=["manual"], production=["gen", "gen2"]), (["gen", "gen2"],))

    def test_lazy_requests_only_selected(self):
        self.assertEqual(self.node.check_lazy_status([True], production=["gen"]), [])
        self.assertEqual(self.node.check_lazy_status([True], production=None), ["production"])
        self.assertEqual(self.node.check_lazy_status([False], legacy=None), ["legacy"])

    def test_missing_selected_branch_raises(self):
        with self.assertRaises(ValueError):
            self.node.route([True], legacy=["manual"], production=[])
        with self.assertRaises(ValueError):
            self.node.route([False], legacy=[None], production=["gen"])

    def test_single_switch_value(self):
        with self.assertRaises(ValueError):
            self.node.route([True, False], production=["gen"])


class MappingTests(unittest.TestCase):
    def test_every_class_has_a_display_name(self):
        self.assertEqual(set(node.NODE_CLASS_MAPPINGS), set(node.NODE_DISPLAY_NAME_MAPPINGS))


if __name__ == "__main__":
    unittest.main()
