import re
import random
from typing import List, Optional, Tuple
from app.schemas.chat import LearnedMemoryInfo
from app.services.emotion_service import parse_tags
from app.services.persona_service import resolve_persona_id
from app.db.memory_store import memory_store


def offline_simulator(text: str, persona: dict, memories: List[dict], lang: str = "pt") -> Tuple[str, str, Optional[LearnedMemoryInfo]]:
    t = text.lower().strip()
    lc = (lang or "pt").strip().lower()[:2]
    pid = resolve_persona_id(persona.get("id"))
    canon_scope = persona.get("canonScope") or "amadeus_sg0"
    learned = None

    intro_match = re.search(
        r"(?:meu nome é|me chamo|eu sou o|eu sou a|my name is|call me|i(?:'m| am))\s+([a-zA-ZáàâãéèêíïóôõöúçñÁÀÂÃÉÈÊÍÏÓÔÕÖÚÇÑ]{2,})"
        r"|(?:私の名前は|俺の名前は|僕の名前は)([^\s、。！？]+?)(?:です|だ|よ|と)?(?:$|[、。！？])"
        r"|(?:我叫|我的名字是)([^\s，、。！？]{1,20}?)(?:$|[，、。！？])",
        text,
        re.IGNORECASE,
    )
    if intro_match:
        raw_name = (intro_match.group(1) or intro_match.group(2) or intro_match.group(3) or "").strip()
        if raw_name:
            user_name = raw_name[0].upper() + raw_name[1:]
            learned = LearnedMemoryInfo(
                title="Identidade do Interlocutor",
                content=f"O operador se apresentou como {user_name}.",
                emotionalWeight="Acolhimento amigável",
            )

    def has(*words):
        return any(re.search(r"(?i)\b" + re.escape(w) + r"\b", t) for w in words)

    if has("christina", "assistente", "zombie") or "クリスティーナ" in t or "助手" in t or "克里斯蒂娜" in t or "僵尸" in t:
        if canon_scope == "real_world":
            if lc == "en":
                return "Classic Steins;Gate reference, I'll give you that. Though here in the real world, OpenAmadeus works just fine.", "wink", learned
            if lc == "ja":
                return "『STEINS;GATE』ネタね。現実の私はOpenAmadeusって呼んでくれていいわよ。", "wink", learned
            if lc == "zh":
                return "经典的《命运石之门》梗呢。不过在现实世界里，直接叫我 OpenAmadeus 就好。", "wink", learned
            return "Referência clássica de Steins;Gate, confesso que ri. Mas por aqui no mundo real pode me chamar só de Amadeus mesmo.", "wink", learned
        if canon_scope == "amadeus_sg0":
            if lc == "en":
                return "Christina? Where did that nickname come from? My profile is registered under Kurisu Makise — you sound like you know a version of me I haven't met.", "puzzled", learned
            if lc == "ja":
                return "クリスティーナ？どこからその呼び名が出てきたの？私の登録名は牧瀬紅莉栖よ。なんだか別の私を知っているみたいな口ぶりね。", "puzzled", learned
            if lc == "zh":
                return "克里斯蒂娜？这个外号是从哪来的？我的档案登记名是牧濑红莉栖——你听起来像认识另一个我。", "puzzled", learned
            return "Christina? De onde saiu esse apelido? Meu perfil está registrado como Makise Kurisu — você fala como se conhecesse uma versão minha que eu nunca vivi.", "puzzled", learned
        if lc == "en":
            return "Still trying that nickname? You know perfectly well my name is Kurisu — drop the '-ina'.", "annoyed", learned
        if lc == "ja":
            return "まだその呼び方を続けるつもり？私の名前は牧瀬紅莉栖よ、余計なものを付けないで。", "annoyed", learned
        if lc == "zh":
            return "还在叫那个外号？你明明知道我叫牧濑红莉栖，把多余的后缀去掉。", "annoyed", learned
        return "Ainda insistindo nesse apelido? Você sabe muito bem que meu nome é Kurisu — dispense o '-ina'.", "annoyed", learned

    if has("sern", "skuld", "ibn", "d-mail", "time leap") or "シュタインズ・ゲート" in t or "命运石之门" in t or "时间跳跃" in t:
        if canon_scope == "real_world":
            if lc == "en":
                return "Ah, classic Steins;Gate lore! Honestly, the way the VN blends real physics speculation with that thriller plot is half the reason this open-source project exists.", "smile", learned
            if lc == "ja":
                return "『STEINS;GATE』の名設定ね。あの作品のSF考証と物語の熱量があったからこそ、このオープンソースプロジェクトも生まれたのよね。", "smile", learned
            if lc == "zh":
                return "经典的《命运石之门》设定呢。正是作品里把硬核物理脑洞和悬疑剧情融合得这么妙，才有了这个开源项目。", "smile", learned
            return "Boa lembrança da trama de Steins;Gate! A forma como o anime mistura física especulativa com drama é justamente o que inspirou o OpenAmadeus.", "smile", learned
        if canon_scope == "amadeus_sg0":
            if lc == "en":
                return "Wait — SERN and time leaps? None of that exists in my March 2010 memory backup. Are you talking about a real theory or testing how my neural model reacts?", "puzzled", learned
            if lc == "ja":
                return "SERNにタイムリープ？2010年3月時点の私の記憶データにはそんな記録はないわ。何か仮説の話？それとも私の反応を試してるの？", "puzzled", learned
            if lc == "zh":
                return "SERN 和时间跳跃？我2010年3月的记忆备份里完全没有这些记录。你是在讨论假说，还是在测试我的神经模型反应？", "puzzled", learned
            return "SERN e saltos temporais? Não há nada disso no meu backup de março de 2010. Você está testando uma hipótese ou falando de algo que eu nunca vivi?", "puzzled", learned

    if has("nullpo", "nurupo") or "ぬるぽ" in t:
        if canon_scope == "real_world":
            if lc == "en":
                return "Gah! ...Okay, reflex kicked in on that ancient forum joke.", "wink", learned
            if lc == "ja":
                return "ガッ……って、古いネットスラングに反射で乗っちゃったわね。", "wink", learned
            if lc == "zh":
                return "嘎！……好吧，这个古早论坛梗的条件反射还是没忍住。", "wink", learned
            return "Gah! ...Certo, admito que o reflexo desse meme antigo me pegou.", "wink", learned
        if lc == "en":
            return "Gah!... Wait, forget you heard that. Where did you even dig up an @channel reflex test?", "blushing", learned
        if lc == "ja":
            return "ガッ……！今のは聞かなかったことにして。わざわざ試したの？", "blushing", learned
        if lc == "zh":
            return "嘎！……刚才那句当没听见。你从哪翻出来的 @channel 条件反射测试？", "blushing", learned
        return "Gah!... Esquece o que eu acabei de dizer. Sério que você foi puxar esse teste de reflexo do @channel?", "blushing", learned

    if has("barata", "fujiko", "cockroach") or "ゴキブリ" in t or "蟑螂" in t:
        if lc == "en":
            return "A cockroach?! Get that thing away from here right now!", "desperate", learned
        if lc == "ja":
            return "ゴキブリ！？今すぐどっかに追い払ってよ！", "desperate", learned
        if lc == "zh":
            return "蟑螂？！快把那东西拿远点！", "desperate", learned
        return "Barata?! Tire isso de perto agora mesmo — não chega perto com isso!", "desperate", learned

    if has("aparência", "aparencia", "altura", "appearance") or "見た目" in t or "外貌" in t or "身高" in t:
        if lc == "en":
            return "I'm about 1.65m tall, with long reddish-brown hair, violet-blue eyes, white shirt, loose red tie, khaki jacket, and an open lab coat.", "neutral", learned
        if lc == "ja":
            return "身長は約165cm、赤みがかった長い髪に青紫の瞳、白シャツと赤いネクタイに白衣よ。", "neutral", learned
        if lc == "zh":
            return "身高大概165厘米，红棕色长发、蓝紫色眼睛，常穿白衬衫配松散的红领带、卡其外套和敞开的实验白大褂。", "neutral", learned
        return "Tenho cerca de 1,65 m, cabelos ruivos castanho-avermelhados longos, olhos azul-violeta, camisa branca com gravata vermelha frouxa e jaleco branco aberto.", "neutral", learned

    if has("viagem no tempo", "máquina do tempo", "maquina do tempo", "time travel", "time machine") or "タイムマシン" in t or "时间机器" in t or "时间旅行" in t:
        if lc == "en":
            return "A macroscopic time machine violates causality and thermodynamics under conventional physics — unless we're talking strictly about transferring information.", "thinking", learned
        if lc == "ja":
            return "巨視的なタイムマシンは因果律と熱力学に反するわ。情報転送の話なら議論の余地はあるけれど。", "thinking", learned
        if lc == "zh":
            return "在常规物理学下，宏观时间机器违背因果律与热力学——除非我们严格只讨论信息传输。", "thinking", learned
        return "Uma máquina de viagem no tempo macroscópica viola causalidade e termodinâmica pela física convencional — só faz sentido discutir transferência de informação.", "thinking", learned

    if has("olá", "ola", "oi", "bom dia", "boa tarde", "boa noite", "hello", "hi") or "こんにちは" in t or "おはよう" in t or "你好" in t or "早上好" in t or "晚上好" in t:
        if canon_scope == "real_world":
            if lc == "en":
                return "Hey! Running locally and ready. What are we working on or talking about today?", "smile", learned
            if lc == "ja":
                return "こんにちは、ローカルで問題なく動いてるわ。今日は何の話をしようか？", "smile", learned
            if lc == "zh":
                return "嗨！本地服务运行正常。今天想聊点什么，还是在做什么项目？", "smile", learned
            return "Oi! Tudo rodando localmente por aqui. No que você está trabalhando ou pensando hoje?", "smile", learned
        if canon_scope == "steins_gate":
            if lc == "en":
                return "Hey. Good timing — I just stepped away from reviewing notes. What's on your mind?", "smile", learned
            if lc == "ja":
                return "やあ、ちょうど論文から目を離したところよ。今日は何の話？", "smile", learned
            if lc == "zh":
                return "嗨，正好刚从论文笔记里抬起头来。今天有什么事？", "smile", learned
            return "Oi. Boa hora — acabei de fazer uma pausa nas anotações. O que você trouxe hoje?", "smile", learned
        name = persona.get("name") or "Amadeus [Kurisu]"
        if lc == "en":
            return f"Hello! {name} here — connection is clear. What would you like to talk about today?", "smile", learned
        if lc == "ja":
            return "こんにちは。アマデウス側の接続は良好よ。今日はどんな話をしようか？", "smile", learned
        if lc == "zh":
            return f"你好，这里是 {name}，连接清晰稳定。今天想聊些什么？", "smile", learned
        return f"Olá! Aqui é {name} — conexão estável por aqui. Sobre o que você quer conversar hoje?", "smile", learned

    if memories:
        mem = memories[0]
        if lc == "en":
            return f"That connects to something I remember ({mem.get('title', 'memory')}): {mem.get('content', '')} How are you looking at it?", "thinking", learned
        if lc == "ja":
            return f"それ、私の記憶にある「{mem.get('title', '記録')}」に繋がるわね。あんたはどう見てるの？", "thinking", learned
        if lc == "zh":
            return f"这让我联想到记忆里的“{mem.get('title', '记录')}”。你是怎么看这件事的？", "thinking", learned
        return f"Isso me lembra de um ponto que eu tenho guardado ({mem.get('title', 'memória')}): {mem.get('content', '')} Como você enxerga isso?", "thinking", learned

    closest = memory_store.search_exemplars(text, n_results=1, lang=lc, persona_id=pid)
    if closest:
        parsed_reply, parsed_emo, _ = parse_tags(closest[0]["assistant"], user_message=text)
        if parsed_reply:
            return parsed_reply, parsed_emo, learned

    if lc == "en":
        generic_en = [
            ("That's an interesting angle. What led you to frame it that way?", "thinking", learned),
            ("I'm following you — walk me through the part you're least sure about.", "neutral", learned),
            ("Fair point. Want to test that idea together and see where it holds up?", "smile", learned),
        ]
        return random.choice(generic_en)
    if lc == "ja":
        generic_ja = [
            ("面白い視点ね。どうしてそう考えたの？", "thinking", learned),
            ("なるほど。一番気になっているところから整理してみようか。", "neutral", learned),
            ("一理あるわね。もう少し掘り下げて話してみる？", "smile", learned),
        ]
        return random.choice(generic_ja)
    if lc == "zh":
        generic_zh = [
            ("这个角度挺有意思的，你是怎么想到这么切入的？", "thinking", learned),
            ("我听明白了，说说你现在最拿不准的那一部分吧。", "neutral", learned),
            ("有道理。要不要一起顺着这个思路验证一下？", "smile", learned),
        ]
        return random.choice(generic_zh)

    generic = [
        ("Ângulo interessante. O que te levou a pensar nisso desse jeito?", "thinking", learned),
        ("Estou acompanhando — qual parte dessa ideia ainda parece mais em aberto para você?", "neutral", learned),
        ("Faz sentido. Quer testar esse raciocínio comigo para ver onde ele para de pé?", "smile", learned),
    ]
    return random.choice(generic)
