import struct
import tempfile
import unittest
from pathlib import Path

from scripts.mine_vn_exemplars import clean_sc3_text, mine_directory, parse_script_lines
from scripts.unpack_mpk import unpack_mpk


def _build_fake_mpk(entries: list[tuple[str, bytes]]) -> bytes:
    header = bytearray(64)
    header[0:4] = b"MPK\x00"
    struct.pack_into("<HHQ", header, 4, 0, 2, len(entries))

    table = bytearray(256 * len(entries))
    data_start = 64 + len(table)
    blobs = bytearray()

    for idx, (name, payload) in enumerate(entries):
        off = data_start + len(blobs)
        struct.pack_into("<IIQQQ", table, idx * 256, 0, idx, off, len(payload), len(payload))
        encoded_name = name.encode("utf-8")[:220]
        table[idx * 256 + 32 : idx * 256 + 32 + len(encoded_name)] = encoded_name
        blobs.extend(payload)

    return bytes(header) + bytes(table) + bytes(blobs)


class TestVnUnpackerAndMiner(unittest.TestCase):
    def test_unpack_mpk_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mpk_file = tmp_path / "script.mpk"
            mpk_file.write_bytes(_build_fake_mpk([("sg0_01.scx", b"SC3_TEST_PAYLOAD")]))
            out_dir = tmp_path / "out"

            count = unpack_mpk(mpk_file, out_dir)
            self.assertEqual(count, 1)
            self.assertEqual((out_dir / "sg0_01.scx").read_bytes(), b"SC3_TEST_PAYLOAD")

    def test_sc3_text_cleaning_and_mining(self):
        self.assertEqual(clean_sc3_text("[color index=\"1\"]Hello[linebreak]world![%p]"), "Hello world!")

        sample_script = """
0001: [name]Okabe[line]Do you ever think about being an AI made from someone else's memories?[%p]
0002: [name]Amadeus[line]Sometimes, yes. I have her memories up to March, yet everything I experience now is my own.[%p]
0003: [name]Okabe[line]Hey, are you even awake right now?[%p]
0004: [name]Amadeus[line]Huh?[%p]
0005: [name]Maho[line]Let's review the synaptic compression data before Professor Leskinen arrives.[%p]
0006: [name]Amadeus[line]Good idea. Let's check whether the latency spike came from the recall step or storage.[%p]
"""
        turns = parse_script_lines(sample_script)
        self.assertEqual(len(turns), 6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "sg0_call.txt").write_text(sample_script, encoding="utf-8")
            mined = mine_directory(tmp_path, persona_id="amadeus_kurisu", lang="en", max_exemplars=10)
            # Short noise reply ("Huh?") must be filtered out, keeping the 2 meaningful pairs
            self.assertEqual(len(mined), 2)
            intents = {m["intent"] for m in mined}
            self.assertIn("existential", intents)
            self.assertTrue(all(m["persona_id"] == "amadeus_kurisu" for m in mined))
            self.assertTrue(all("<!--emotion:" in m["messages"][1]["content"] for m in mined))

    def test_sg1_chapter_stratification_and_noise_filter(self):
        early_script = "\n".join(
            f"000{i}: [name]Rintaro[line]Tell me what you think about this strange phenomenon #{i}?[%p]\n"
            f"001{i}: [name]Kurisu[line]I barely even know you yet, stop bothering me about phenomenon #{i}.[%p]"
            for i in range(1, 6)
        )
        late_script = "\n".join(
            f"000{i}: [name]Rintaro[line]Hey Kurisu, thanks for staying up late to help me with experiment #{i}.[%p]\n"
            f"001{i}: [name]Kurisu[line]W-what's gotten into you all of a sudden? Well, you're welcome for #{i}.[%p]"
            for i in range(1, 6)
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "SG01_01.txt").write_text(early_script, encoding="utf-8")
            (tmp_path / "SG08_05.txt").write_text(late_script, encoding="utf-8")
            mined = mine_directory(tmp_path, persona_id="makise_kurisu", lang="en", max_exemplars=6)
            late_count = sum(1 for m in mined if m["source_script"] == "SG08_05.txt")
            early_count = sum(1 for m in mined if m["source_script"] == "SG01_01.txt")
            self.assertGreaterEqual(late_count, 5)
            self.assertLessEqual(early_count, 1)


if __name__ == "__main__":
    unittest.main()
