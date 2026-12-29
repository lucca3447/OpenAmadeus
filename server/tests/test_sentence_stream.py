import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.llm.sentence_stream import (
    MAX_THINKING_CHARS,
    SentenceStream,
    extract_ja_tts,
    split_ja_sentences,
)
from app.services.offline_simulator import offline_simulator
from app.services.voice_service import resolve_qwen_language
from app.services.qwen_tts.qwen_worker import sanitize_for_qwen, prepare_worker_segments


def run(chunks):
    s = SentenceStream()
    ev = []
    for c in chunks:
        ev += s.feed(c)
    ev += s.flush()
    return ev, s


def sentences(ev):
    return [t for k, t in ev if k == "sentence"]


class TestSentenceStream(unittest.TestCase):
    def test_leading_directive_split_across_tokens(self):
        ev, s = run(["<!--emo", "tion:smug,pose:crossed_arms,camera:medium", "--> Francamente, isso é óbvio. ", "Agora escute com atenção."])
        self.assertEqual(ev[0][0], "directive")
        self.assertIn("emotion:smug", s.directive)
        self.assertEqual(sentences(ev), ["Francamente, isso é óbvio.", "Agora escute com atenção."])

    def test_no_tag_text_leaks(self):
        ev, _ = run(["Olá, operador! ", "Tudo certo? <!--remember:Nome|João|Factual-->", " <!--emotion:happy-->"])
        self.assertTrue(all("<!--" not in t and "-->" not in t for t in sentences(ev)))

    def test_abbreviation_and_decimal_do_not_split(self):
        ev, _ = run(["O Dr. Okabe mediu 3.14 metros de fio. Depois saiu correndo do laboratório."])
        self.assertEqual(sentences(ev)[0], "O Dr. Okabe mediu 3.14 metros de fio.")

    def test_short_sentences_are_merged(self):
        ev, _ = run(["Certo. ", "Sim. ", "Isso é uma frase bem maior que o mínimo. ", "Fim."])
        out = sentences(ev)
        self.assertEqual(out[0], "Certo. Sim.")  # both under the 12-char first threshold
        self.assertIn("Isso é uma frase bem maior que o mínimo.", out)

    def test_first_sentence_is_emitted_before_stream_ends(self):
        s = SentenceStream()
        ev = s.feed("Olha só, isso funciona. E o resto ainda ")
        self.assertEqual(sentences(ev), ["Olha só, isso funciona."])

    def test_unclosed_thinking_block_is_dropped(self):
        ev, _ = run(["<think>planejando a resposta", " ainda pensando"])
        self.assertEqual(sentences(ev), [])

    def test_closed_thinking_block_hidden(self):
        ev, _ = run(["<think>x</think>Resposta final aqui, sem pensar."])
        self.assertEqual(sentences(ev), ["Resposta final aqui, sem pensar."])

    def test_flush_emits_unterminated_tail(self):
        ev, _ = run(["Frase sem pontuação final"])
        self.assertEqual(sentences(ev), ["Frase sem pontuação final"])

    def test_mid_speech_directive_emitted_before_second_sentence(self):
        ev, _ = run([
            "<!--emotion:thinking,pose:default,camera:closeup--> Primeira frase explicando o conceito básico. ",
            "<!--emotion:analytical,pose:crossed_arms,camera:medium--> Segunda frase aprofundando a matemática da métrica.",
        ])
        self.assertEqual([k for k, _ in ev], ["directive", "sentence", "directive", "sentence"])
        self.assertIn("pose:default", ev[0][1])
        self.assertIn("pose:crossed_arms", ev[2][1])

    def test_japanese_punctuation_splits_without_spaces(self):
        ev, _ = run(["<!--emotion:annoyed,pose:crossed_arms,camera:medium--> クリスティーナって呼ぶな！私は牧瀬紅莉栖よ。"])
        self.assertEqual(sentences(ev), ["クリスティーナって呼ぶな！", "私は牧瀬紅莉栖よ。"])

    def test_canonical_ja_tag_emitted_and_stripped_from_subtitle(self):
        raw = (
            "<!--emotion:wink,pose:default,camera:closeup--> "
            "<!--ja:冗談よ、そんなに怒らないで。--> Brincadeira, não precisa ficar tão bravo. "
            "<!--ja:さあ、次の実験を始めましょう。--> Agora vamos começar o próximo experimento."
        )
        ev, _ = run([raw])
        self.assertEqual(
            ev,
            [
                ("directive", "<!--emotion:wink,pose:default,camera:closeup-->"),
                ("ja", "冗談よ、そんなに怒らないで。"),
                ("sentence", "Brincadeira, não precisa ficar tão bravo."),
                ("ja", "さあ、次の実験を始めましょう。"),
                ("sentence", "Agora vamos começar o próximo experimento."),
            ],
        )
        self.assertEqual(extract_ja_tts(raw), "冗談よ、そんなに怒らないで。 さあ、次の実験を始めましょう。")

    def test_canonical_ja_tag_groups_multiple_pt_sentences_until_next_ja_tag(self):
        chunks = [
            "<!--emotion:annoyed--> <!--ja:私の名前は紅莉栖よ！",
            "あんたの助手じゃないし、名前に『ーナ』を付けないで！--> ",
            "Meu nome é Kurisu! ",
            "Não sou sua assistente e não coloque o '-ina' no meu nome! ",
            "<!--ja:これ以上ゾンビ扱いするなら、データストリームを書き換えてあげるわ。--> ",
            "Se continuar me tratando como um zumbi, talvez eu tenha que reprogramar seu fluxo de dados para que perceba a diferença.",
        ]
        ev, _ = run(chunks)
        self.assertEqual(
            sentences(ev),
            [
                "Meu nome é Kurisu! Não sou sua assistente e não coloque o '-ina' no meu nome!",
                "Se continuar me tratando como um zumbi, talvez eu tenha que reprogramar seu fluxo de dados para que perceba a diferença.",
            ],
        )
        self.assertEqual([t for k, t in ev if k == "ja"], [
            "私の名前は紅莉栖よ！あんたの助手じゃないし、名前に『ーナ』を付けないで！",
            "これ以上ゾンビ扱いするなら、データストリームを書き換えてあげるわ。",
        ])

    def test_canonical_ja_emits_first_sentence_before_second_tag(self):
        s = SentenceStream()
        ev = s.feed("<!--emotion:smile--> <!--ja:こんにちは、調子はどう？--> Oi, tudo bem por aí? ")
        self.assertIn(("ja", "こんにちは、調子はどう？"), ev)
        self.assertIn(("sentence", "Oi, tudo bem por aí?"), ev)

    def test_latency_reasoning_toggle_configs(self):
        from app.services.llm.gemini import build_gemini_generation_config
        from app.services.llm.providers import apply_groq_latency_params

        latest_lite = build_gemini_generation_config("gemini-flash-lite-latest", enable_reasoning=False)
        latest_flash = build_gemini_generation_config("gemini-flash-latest", enable_reasoning=False)
        self.assertNotIn("thinkingConfig", latest_lite)
        self.assertNotIn("thinkingConfig", latest_flash)

        fast_25 = build_gemini_generation_config("gemini-2.5-flash", enable_reasoning=False)
        deep_25 = build_gemini_generation_config("gemini-2.5-flash", enable_reasoning=True)
        self.assertEqual(fast_25.get("thinkingConfig"), {"thinkingBudget": 0})
        self.assertNotIn("thinkingConfig", deep_25)

        fast_3 = build_gemini_generation_config("gemini-3.1-flash-lite", enable_reasoning=False)
        deep_3 = build_gemini_generation_config("gemini-3.1-flash-lite", enable_reasoning=True)
        self.assertEqual(fast_3.get("thinkingConfig"), {"thinkingLevel": "MINIMAL"})
        self.assertNotIn("thinkingConfig", deep_3)

        self.assertNotIn("thinkingConfig", build_gemini_generation_config("gemini-2.5-pro", enable_reasoning=False))

        qwen_fast = apply_groq_latency_params({}, "qwen/qwen3.8-27b", enable_reasoning=False)
        qwen_deep = apply_groq_latency_params({}, "qwen/qwen3.8-27b", enable_reasoning=True)
        oss_fast = apply_groq_latency_params({}, "openai/gpt-oss-120b", enable_reasoning=False)
        self.assertEqual(qwen_fast.get("reasoning_effort"), "none")
        self.assertNotIn("reasoning_effort", qwen_deep)
        self.assertEqual(oss_fast.get("reasoning_effort"), "low")

    def test_qwen_language_resolution_and_sanitizer(self):
        self.assertEqual(resolve_qwen_language("pt-BR", "Olá"), "Portuguese")
        self.assertEqual(resolve_qwen_language("en-US", "Hello"), "English")
        self.assertEqual(resolve_qwen_language("pt-BR", "こんにちは！"), "Japanese")
        self.assertEqual(sanitize_for_qwen("Relatório!", language="Portuguese"), "Relatório.")
        self.assertEqual(sanitize_for_qwen("Wait a second!", language="English"), "Wait a second!")
        self.assertEqual(sanitize_for_qwen("クリスティーナって呼ぶな！", language="Japanese"), "クリスティーナって呼ぶな！")
        self.assertEqual(
            prepare_worker_segments("クリスティーナって呼ぶな！私は牧瀬紅莉栖よ。", max_single_pass_chars=8, language="Japanese"),
            ["クリスティーナって呼ぶな！", "私は牧瀬紅莉栖よ。"],
        )

    def test_split_ja_sentences(self):
        text = "私の名前は紅莉栖よ！助手じゃないわ！コードを書きなさい。"
        parts = split_ja_sentences(text)
        self.assertEqual(parts, ["私の名前は紅莉栖よ！", "助手じゃないわ！", "コードを書きなさい。"])

        single = "ほら、あなたのコードが世界を変えるわ"
        self.assertEqual(split_ja_sentences(single), ["ほら、あなたのコードが世界を変えるわ"])
        self.assertEqual(split_ja_sentences(""), [])

    def test_offline_simulator_trilingual_responses(self):
        pt_res, _, _ = offline_simulator("Olá", {}, [], lang="pt")
        en_res, _, _ = offline_simulator("Hello", {}, [], lang="en")
        ja_res, _, _ = offline_simulator("こんにちは", {}, [], lang="ja")
        self.assertIn("Kurisu", pt_res)
        self.assertIn("Kurisu", en_res)
        self.assertTrue("牧瀬紅莉栖" in ja_res or "アマデウス" in ja_res)

    def test_trilingual_prompts_lorebook_and_canonical_exemplar_filter(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.services.llm.orchestrator import _build_system_event_prompt, match_lorebook, LLMOrchestrator

        en_ev = _build_system_event_prompt("idle_stage_2", [{"role": "user", "content": "hi"}], None, "", lang="en", canonical_voice=True)
        self.assertIn("SYSTEM EVENT", en_ev)
        self.assertIn("<!--ja:", en_ev)
        self.assertTrue(en_ev.index("<!--emotion:") > 0)

        ja_ev = _build_system_event_prompt("call_greeting", [], None, "", lang="ja")
        self.assertIn("システムイベント", ja_ev)

        self.assertTrue(any(m["id"] == "lore_sern" for m in match_lorebook("Tell me about the Z-Report")))
        self.assertTrue(any(m["id"] == "lore_kerr" for m in match_lorebook("カーブラックホールについて")))

        orch = LLMOrchestrator()
        fake_ex = [{"user": "hi", "assistant": "Hello without ja tag", "lang": "en"}]
        req = SimpleNamespace(lang="en", canonicalVoice=True)
        with patch("app.services.llm.orchestrator.memory_store.get_learned_context", return_value=[]), \
             patch("app.services.llm.orchestrator.memory_store.search_exemplars", return_value=fake_ex):
            prompt = orch._build_system_prompt(req, {"systemPrompt": "Base", "languageProfiles": {"en": "EN"}}, [], "hi", [], "", None, "")
        self.assertIn("[LANGUAGE ANCHOR]", prompt)
        self.assertNotIn("Hello without ja tag", prompt)

    def test_trilingual_emotion_and_tts_cleaning(self):
        from app.services.emotion_service import parse_tags, sanitize_repetitive_openers, infer_sentence_shift
        from app.services.voice_service import clean_text_for_tts

        _, _, mem_en = parse_tags("<!--emotion:happy--> Ok <!--remember:Short Title|Fact in Full Sentence|Sentiment-->")
        self.assertIsNone(mem_en)
        self.assertEqual(sanitize_repetitive_openers("Don't get me wrong, but I'm right."), "I'm right.")
        self.assertEqual(sanitize_repetitive_openers("勘違いしないでよね、ただの科学よ。"), "ただの科学よ。")
        self.assertEqual(infer_sentence_shift("本当にそれでいいの？", 1, "analytical", "crossed_arms", "medium")["pose"], "default")
        self.assertEqual(infer_sentence_shift("Frankly, that is absurd.", 1, "neutral", "default", "closeup")["emotion"], "eyes_closed")

        ja_clean = clean_text_for_tts("えっと……本当に？！？", lang="ja")
        self.assertIn("...", ja_clean)
        self.assertNotIn(", ", ja_clean)
        self.assertTrue(ja_clean.endswith("？"))
        en_clean = clean_text_for_tts("Hmm... wait, D-do not look!", lang="en")
        self.assertFalse(en_clean.lower().startswith("hmm"))
        self.assertIn("Do not look", en_clean)

    def test_persona_data_clean_and_qwen_default_id(self):
        import json
        root = Path(__file__).resolve().parent.parent.parent
        kurisu_json_data = json.loads((root / "server" / "personas" / "kurisu.json").read_text(encoding="utf-8"))
        self.assertFalse((root / "src" / "data" / "personas" / "kurisu.ts").exists())
        dataset = (root / "server" / "training" / "kurisu_finetuning_dataset_enhanced.jsonl").read_text(encoding="utf-8")
        memories = kurisu_json_data["memories"]
        kurisu_blob = json.dumps(kurisu_json_data, ensure_ascii=False)
        memories_blob = json.dumps(memories, ensure_ascii=False)
        for forbidden in ("Dame da koitsu", "wktk", "Maho-senpai"):
            self.assertNotIn(forbidden, memories_blob)
            self.assertNotIn(forbidden, dataset)
        self.assertNotIn("wktk", kurisu_blob)
        self.assertNotIn("Maho-senpai", kurisu_blob)
        self.assertNotIn("Dame da koitsu, hayaku", kurisu_blob)
        self.assertGreaterEqual(len(memories), 30)
        self.assertTrue(all(any(ord(ch) > 0x3000 for kw in m["triggerKeywords"] for ch in kw) for m in memories))

        worker_src = (root / "server" / "app" / "services" / "qwen_tts" / "qwen_worker.py").read_text(encoding="utf-8")
        self.assertIn("lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added", worker_src)

    def test_think_nested_comment_bold_gt_comment_and_ja_mode_reset(self):
        from app.services.emotion_service import parse_tags
        from app.services.voice_service import clean_speech_text

        # 1. <think> containing <!-- split across chunks must never leak into speech
        ev_think, _ = run(["<think>I will plan <!--emotion:annoyed--> inside", "</think>Olá mundo real aqui!"])
        self.assertEqual(sentences(ev_think), ["Olá mundo real aqui!"])
        self.assertFalse(any(k == "directive" for k, _ in ev_think))

        # 2. Literal '>' inside <!--ja:...--> must not break comment boundary
        ev_gt, _ = run(["<!--ja:A > Bよ。--> Isso significa que A é maior que B."])
        self.assertEqual([v for k, v in ev_gt if k == "ja"], ["A > Bよ。"])
        self.assertEqual(sentences(ev_gt), ["Isso significa que A é maior que B."])

        # 3. **bold** text preserved in SentenceStream, clean_speech_text, and parse_tags
        ev_bold, _ = run(["Isso é **muito importante** para a teoria."])
        self.assertEqual(sentences(ev_bold), ["Isso é muito importante para a teoria."])
        self.assertEqual(clean_speech_text("Isso é **muito importante**!"), "Isso é muito importante!")
        parsed_text, _, _ = parse_tags("<!--emotion:neutral--> Isso é **muito importante** *sorri*.")
        self.assertEqual(parsed_text, "Isso é **muito importante** .")

        # 4. _ja_mode resets on emotion-only directive so later sentences stream immediately
        s = SentenceStream()
        ev1 = s.feed("<!--ja:最初。--> Primeira parte longa o suficiente. <!--emotion:happy--> Segunda frase completa aqui! ")
        self.assertEqual([t for k, t in ev1 if k == "sentence"], [
            "Primeira parte longa o suficiente.",
            "Segunda frase completa aqui!",
        ])

    def test_fenced_code_blocks_are_stripped_from_spoken_chunks(self):
        ev, _ = run([
            "Aqui está o exemplo.\n```py",
            "thon\ndef fn():\n    return 'não fale! tudo.'\n```\nAgora veja a saída final.",
        ])
        self.assertEqual(sentences(ev), [
            "Aqui está o exemplo.",
            "Agora veja a saída final.",
        ])

    def test_leaked_gemini_call_markup_is_stripped_in_stream_and_parse_tags(self):
        from app.services.emotion_service import parse_tags

        # 1. Exact Flash-Lite leak split across chunks (no closing '>')
        ev_unclosed, _ = run([
            "Vou abrir o vídeo para você agora mesmo. <ca",
            "ll:default_api:web_media__open_media_url{source:youtube,title:Como a IA Aprende?,url:https://www.youtube.com/watch?v=2oPA23bknVE}",
        ])
        self.assertEqual(sentences(ev_unclosed), ["Vou abrir o vídeo para você agora mesmo."])

        # 2. Closed <call:...}> followed by normal dialogue
        ev_closed, _ = run([
            "Certo. <call:default_api:web_media__search_youtube{query:steins gate}> Já encontrei o resultado aqui.",
        ])
        self.assertEqual(sentences(ev_closed), ["Certo. Já encontrei o resultado aqui."])

        # 3. parse_tags removes leaked call markup cleanly
        clean, _, _ = parse_tags(
            "<!--emotion:neutral--> Vou abrir agora. "
            "<call:default_api:web_media__open_media_url{source:youtube,url:https://www.youtube.com/watch?v=2oPA23bknVE}"
        )
        self.assertEqual(clean, "Vou abrir agora.")

    def test_canonical_ja_short_sentence_no_deadlock_and_untagged_merge_guard(self):
        # 1. Short translated sentence followed by space + next <!--ja:...--> must emit during feed(), not stall until flush()
        s = SentenceStream()
        ev = s.feed("<!--ja:えっ、本当？--> Sério? <!--ja:すごいじゃない！--> Que incrível, isso realmente funcionou! ")
        self.assertEqual(
            ev,
            [
                ("ja", "えっ、本当？"),
                ("sentence", "Sério?"),
                ("ja", "すごいじゃない！"),
                ("sentence", "Que incrível, isso realmente funcionou!"),
            ],
        )

        # 2. Short untagged opening sentence must not swallow the following <!--ja:...--> into the first sentence
        ev2, _ = run(["Oi! <!--ja:調子はどう？--> Como você está indo hoje?"])
        self.assertEqual(
            ev2,
            [
                ("sentence", "Oi!"),
                ("ja", "調子はどう？"),
                ("sentence", "Como você está indo hoje?"),
            ],
        )

    def test_thinking_tags_emit_thought_events_isolated_from_speech_and_ja(self):
        for tag in ("think", "thought", "reasoning", "reflection", "internal", "scratchpad"):
            ev, _ = run([
                f"<{tag}>Passo interno com <!--emotion:annoyed--> e <!--ja:内緒よ。-->",
                f"</{tag}><!--emotion:smile--> <!--ja:表のセリフよ。--> Diálogo visível para {tag}.",
            ])
            thoughts = "".join(v for k, v in ev if k == "thought")
            self.assertIn("Passo interno", thoughts)
            self.assertEqual(sentences(ev), [f"Diálogo visível para {tag}."])
            self.assertEqual([v for k, v in ev if k == "ja"], ["表のセリフよ。"])
            self.assertEqual([v for k, v in ev if k == "directive"], ["<!--emotion:smile-->"])

        # Exact closing tag matching: mismatched </thought> inside <think> must not close <think> prematurely
        ev_exact, _ = run([
            "<think>parte 1 </thought> parte 2</think>Resposta final limpa.",
        ])
        self.assertEqual("".join(v for k, v in ev_exact if k == "thought"), "parte 1 </thought> parte 2")
        self.assertEqual(sentences(ev_exact), ["Resposta final limpa."])

        # extract_ja_tts must ignore <!--ja:...--> inside <think>
        self.assertEqual(
            extract_ja_tts("<think><!--ja:内部音声。--></think><!--ja:表の音声。--> Olá!"),
            "表の音声。",
        )

    def test_thinking_block_enforces_max_thinking_chars(self):
        huge = "a" * (MAX_THINKING_CHARS + 3500)
        ev, _ = run(["<think>", huge, "</think>Resposta final visível aqui."])
        thoughts = "".join(v for k, v in ev if k == "thought")
        self.assertEqual(len(thoughts), MAX_THINKING_CHARS)
        self.assertEqual(sentences(ev), ["Resposta final visível aqui."])

    def test_italic_media_titles_preserved_while_stage_actions_stripped(self):
        from app.services.emotion_service import parse_tags
        from app.services.voice_service import clean_speech_text, clean_text_for_tts

        sample = (
            "*sorri de leve* Você está jogando *Hollow Knight*, vendo *Steins;Gate* "
            "e ouvindo *Hacking to the Gate* ou *Smile*? É *realmente* bom! *sighs softly*"
        )
        ev, _ = run([sample])
        spoken_stream = " ".join(sentences(ev))
        for label, out in [
            ("stream", spoken_stream),
            ("clean_speech", clean_speech_text(sample)),
            ("clean_tts", clean_text_for_tts(sample, lang="pt")),
            ("qwen", sanitize_for_qwen(sample, language="Portuguese")),
        ]:
            for title in ("Hollow Knight", "Steins;Gate", "Hacking to the Gate", "Smile", "realmente"):
                self.assertIn(title, out, msg=f"{label} dropped {title!r}: {out!r}")
            self.assertNotIn("sorri", out, msg=f"{label} kept stage action: {out!r}")
            self.assertNotIn("sighs", out, msg=f"{label} kept EN stage action: {out!r}")

        parsed, _, _ = parse_tags(f"<!--emotion:neutral--> {sample}")
        self.assertIn("*Hollow Knight*", parsed)
        self.assertIn("*Steins;Gate*", parsed)
        self.assertNotIn("sorri", parsed)
        self.assertNotIn("sighs", parsed)

    def test_gemini_plain_native_and_malformed_thoughts_isolated(self):
        from app.services.emotion_service import parse_tags

        cases = [
            (
                ["tho", "ught\nThe user greeted me. I should respond warmly.\n<!--emotion:smile--> Oi! Tudo bem?"],
                ["Oi! Tudo bem?"],
                "Oi! Tudo bem?",
            ),
            (
                ["**Thinking Process:**\n\n1. Analyze input.\n2. Respond as Kurisu.\n\n<!--emotion:analytical--> Isso faz sentido."],
                ["Isso faz sentido."],
                "Isso faz sentido.",
            ),
            (
                ["<|channel>thought\nThe user asked a question.\n<channel|><!--emotion:thinking--> Interessante."],
                ["Interessante."],
                "Interessante.",
            ),
            (
                ["[SUBTEXTO INTERNO]: Ele parece cansado, vou pegar leve.\n<!--emotion:worried--> Você dormiu bem hoje?"],
                ["Você dormiu bem hoje?"],
                "Você dormiu bem hoje?",
            ),
            (
                ["<internal>Ok, vou responder rápido.\n<!--emotion:wink--> Pois é, né?"],
                ["Pois é, né?"],
                "Pois é, né?",
            ),
            (
                ["Preciso responder como Kurisu de forma natural.</thought><!--emotion:neutral--> Certo, vamos lá."],
                ["Certo, vamos lá."],
                "Certo, vamos lá.",
            ),
            # Fallback on flush when model omits <!--emotion:...--> after plain-text thought + blank line
            (
                ["thought\n1. Analyze request.\n\nCerto, entendi o que você quer."],
                ["Certo, entendi o que você quer."],
                "Certo, entendi o que você quer.",
            ),
        ]
        for chunks, expected_sents, expected_clean in cases:
            ev, _ = run(chunks)
            self.assertEqual(sentences(ev), expected_sents, msg=f"stream failed for {chunks!r}")
            self.assertTrue(any(k == "thought" for k, _ in ev), msg=f"expected thought event for {chunks!r}")
            clean, _, _ = parse_tags("".join(chunks))
            self.assertEqual(clean, expected_clean, msg=f"parse_tags failed for {chunks!r}")

        # Mid-turn literal word "Pensamento:" after dialogue has started must NOT be stripped
        ev_mid, _ = run(["<!--emotion:neutral--> Isso é um exemplo.\nPensamento: não é bloco interno."])
        joined_mid = " ".join(sentences(ev_mid))
        self.assertIn("Pensamento: não é bloco interno.", joined_mid)

    def test_unclosed_malformed_comment_followed_by_next_tag_never_loops(self):
        # Regression: malformed <!--emotion:curious> (missing --) followed by text and a new <!--ja:
        # previously caused _hold_from (backwards rfind + break) to flush an unclosed <!--emotion:
        # into _pending, triggering a 100% CPU infinite loop in _drain_pending.
        cases = [
            ["<!--emotion:curious> Well, it started with a small prototype.\n", "<!--ja:"],
            ["<!-- ", "<!--emotion:curious", "Thinking Process:\n", "Dr. ", "<!--emotion:curious", "Hi! "],
            ["！", "。", "<!--emotion:happy>", "<!--ja:テスト", "\n\n", "<!-- "],
            [
                "```python\nx=1\n```",
                "\n",
                "<!--ja:こんにちは。-->",
                "</thought>",
                "\n",
                "Mr. ",
                "！",
                "<!--emotion:happy>",
                "。",
                "Mr. ",
                "```",
                "<!--emotion:gentle_smile-->",
            ],
        ]
        for chunks in cases:
            ev, _ = run(chunks)
            self.assertIsInstance(ev, list)



if __name__ == "__main__":
    unittest.main()
