"""Trilingual (PT / EN / JA) HITL tool approval prompt & resolution copy builders."""

import re
from typing import Any, Dict, List, Tuple

from app.core.media_policy import detect_media_source

_SOURCE_LABELS = {
    "youtube": "YouTube",
    "youtube_music": "YouTube Music",
    "spotify": "Spotify",
    "apple_music": "Apple Music",
    "wikipedia": "Wikipedia",
}

_COMMENT_TAG_RE = re.compile(r"<!--[\s\S]*?(?:-->|$)")


def _sanitize_prompt_label(value: Any, max_len: int = 100) -> str:
    clean = _COMMENT_TAG_RE.sub("", str(value or ""))
    clean = clean.replace("<", "").replace(">", "")
    return re.sub(r"\s+", " ", clean).strip()[:max_len]


def _describe_open_media_target(args: Dict[str, Any], lang: str = "pt") -> Tuple[str, str]:
    title = _sanitize_prompt_label(args.get("title"), 100)
    url = str(args.get("url") or "").strip()
    raw_src = str(args.get("source") or "").strip().lower()
    src_key = raw_src if raw_src in _SOURCE_LABELS else detect_media_source(url)
    platform = _SOURCE_LABELS.get(src_key) or ("navegador" if lang == "pt" else ("ブラウザ" if lang == "ja" else "browser"))
    return title, platform


def _describe_approval_action(record: Dict[str, Any], lang: str = "pt") -> str:
    lc = (lang or "pt").strip().lower()[:2]
    mcp_name = _sanitize_prompt_label(str(record.get("mcp_name") or record.get("tool_name") or "").split("__")[-1], 64)
    args = record.get("arguments") if isinstance(record.get("arguments"), dict) else {}
    filename = args.get("filename")
    if mcp_name == "write_lab_note" and isinstance(filename, str) and filename.strip():
        clean_fn = _sanitize_prompt_label(filename, 80)
        if lc == "en":
            return f'the note "{clean_fn}"'
        if lc == "ja":
            return f'ノート「{clean_fn}」'
        return f'a nota "{clean_fn}"'
    if mcp_name == "open_media_url":
        title, platform = _describe_open_media_target(args, lc)
        if title:
            if lc == "en":
                return f'"{title}" on {platform}'
            if lc == "ja":
                return f'{platform}の「{title}」'
            return f'"{title}" no {platform}'
        if lc == "en":
            return f"the {platform} link"
        if lc == "ja":
            return f"{platform}のリンク"
        return f"o link do {platform}"
    human = mcp_name.replace("_", " ").strip()
    if human:
        return human
    return {"en": "this action", "ja": "この操作"}.get(lc, "esta ação")


def build_approval_prompt_reply(
    pending_approvals: List[Dict[str, Any]],
    lang: str = "pt",
    *,
    with_tag: bool = True,
    canonical_voice: bool = False,
) -> str:
    lc = (lang or "pt").strip().lower()[:2]
    if len(pending_approvals) == 1:
        appr = pending_approvals[0]
        mcp_name = str(appr.get("mcp_name") or appr.get("tool_name") or "").split("__")[-1].strip()
        args = appr.get("arguments") if isinstance(appr.get("arguments"), dict) else {}
        filename = args.get("filename")
        if mcp_name == "write_lab_note" and isinstance(filename, str) and filename.strip():
            clean_fn = _sanitize_prompt_label(filename, 80)
            ja_text = f'ノート「{clean_fn}」を保存する準備ができたわ。書き込む前に下のボタンで確認してちょうだい。'
            if lc == "en":
                text = f'I have the note "{clean_fn}" ready to save — please confirm below before I write it.'
            elif lc == "ja":
                text = ja_text
            else:
                text = f'Preparei a nota "{clean_fn}" para gravação, mas preciso da sua confirmação aqui embaixo antes de salvar.'
        elif mcp_name == "open_media_url":
            title, platform = _describe_open_media_target(args, lc)
            ja_title, ja_platform = _describe_open_media_target(args, "ja")
            ja_target = f"{ja_platform}で「{ja_title}」" if ja_title else f"{ja_platform}のリンク"
            ja_text = f"{ja_target}を見つけたわ。ブラウザで開くなら下のボタンで確認してね。"
            if lc == "en":
                target = f'"{title}" on {platform}' if title else f"this {platform} link"
                text = f"I found {target} — confirm below if you want me to open it in your browser."
            elif lc == "ja":
                text = ja_text
            else:
                target = f'"{title}" no {platform}' if title else f"esse link no {platform}"
                text = f"Encontrei {target} — confirme aqui embaixo se quiser que eu abra no navegador."
        else:
            desc = _describe_approval_action(appr, lc)
            desc_ja = _describe_approval_action(appr, "ja")
            ja_text = f"「{desc_ja}」を実行する前に、下のボタンで確認をお願いね。"
            if lc == "en":
                text = f"I need your confirmation below before I run {desc}."
            elif lc == "ja":
                text = ja_text
            else:
                text = f"Preciso da sua confirmação aqui embaixo antes de executar {desc}."
    else:
        descs = ", ".join(_describe_approval_action(a, lc) for a in pending_approvals)
        descs_ja = "、".join(_describe_approval_action(a, "ja") for a in pending_approvals)
        ja_text = f"いくつかの操作（{descs_ja}）を準備したわ。実行する前に下のボタンで確認してね。"
        if lc == "en":
            text = f"I prepared these actions ({descs}), and I need your confirmation below before running them."
        elif lc == "ja":
            text = ja_text
        else:
            text = f"Separei essas ações ({descs}) e preciso da sua confirmação aqui embaixo antes de executar."

    spoken = f"<!--ja:{ja_text}--> {text}" if (canonical_voice and lc != "ja") else text
    if with_tag:
        return f"<!--emotion:serious,pose:crossed_arms,camera:medium--> {spoken}"
    return spoken


def build_approval_resolution_reply(
    record: Dict[str, Any],
    *,
    action: str,
    ok: bool = True,
    lang: str = "pt",
) -> Dict[str, str]:
    lc = (lang or "pt").strip().lower()[:2]
    mcp_name = str(record.get("mcp_name") or record.get("tool_name") or "").split("__")[-1].strip()
    args = record.get("arguments") if isinstance(record.get("arguments"), dict) else {}
    filename = args.get("filename")
    is_note = mcp_name == "write_lab_note" and isinstance(filename, str) and filename.strip()
    is_media = mcp_name == "open_media_url"
    clean_fn = _sanitize_prompt_label(filename, 80) if is_note else ""
    media_title, _media_platform = _describe_open_media_target(args, lc) if is_media else ("", "")

    if action == "reject":
        if is_note:
            ja_msg = f"了解、ノート「{clean_fn}」の保存はキャンセルしたわ。何も変更していないから安心して。"
        elif is_media:
            ja_msg = "了解、リンクはまだ開かずにそのままにしておくわ。"
        else:
            ja_msg = "了解、操作はキャンセルしたわ。何も変更していないから安心して。"
        if lc == "en":
            if is_note:
                msg = f'Understood — I cancelled saving the note "{clean_fn}". Nothing was modified.'
            elif is_media:
                msg = "Understood — I left that link closed for now."
            else:
                msg = "Understood — I cancelled the operation and didn't change anything."
        elif lc == "ja":
            msg = ja_msg
        else:
            if is_note:
                msg = f'Certo, cancelei a gravação da nota "{clean_fn}" — nada foi alterado.'
            elif is_media:
                msg = "Certo, deixei o link fechado por enquanto."
            else:
                msg = "Certo, cancelei a operação — nada foi alterado."
        return {"message": msg, "tts_ja": ja_msg, "emotion": "neutral"}

    if ok:
        desc_ja = _describe_approval_action(record, "ja")
        if is_note:
            ja_msg = f"完了よ。ノート「{clean_fn}」をしっかり保存しておいたわ。"
        elif is_media:
            ja_msg = f"「{media_title}」をブラウザで開いたわよ。" if media_title else "リンクをブラウザで開いたわよ。"
        else:
            ja_msg = f"{desc_ja}の実行が完了したわ。"
        if lc == "en":
            desc_en = _describe_approval_action(record, "en")
            if is_note:
                msg = f'Done — I saved the note "{clean_fn}" for you.'
            elif is_media:
                msg = f'Done — I opened "{media_title}" in your browser.' if media_title else "Done — I opened the link in your browser."
            else:
                msg = f"Done — {desc_en} completed successfully."
        elif lc == "ja":
            msg = ja_msg
        else:
            desc_pt = _describe_approval_action(record, "pt")
            if is_note:
                msg = f'Pronto, já deixei a nota "{clean_fn}" salva nos registros.'
            elif is_media:
                msg = f'Pronto, abri "{media_title}" no seu navegador.' if media_title else "Pronto, abri o link no seu navegador."
            else:
                msg = f"Pronto, concluí a execução de {desc_pt} sem erros."
        return {"message": msg, "tts_ja": ja_msg, "emotion": "smile"}

    desc_ja = _describe_approval_action(record, "ja")
    if is_note:
        ja_msg = f"ノート「{clean_fn}」を保存しようとしたけれど、エラーが発生したわ。"
    elif is_media:
        ja_msg = "リンクを開こうとしたけれど、ブラウザで開けなかったわ。"
    else:
        ja_msg = f"{desc_ja}の実行中にエラーが発生したわ。"
    if lc == "en":
        desc_en = _describe_approval_action(record, "en")
        if is_note:
            msg = f'I tried to save "{clean_fn}", but the execution failed.'
        elif is_media:
            msg = f'I tried to open "{media_title}", but could not launch the link.' if media_title else "I could not open that link in the browser."
        else:
            msg = f"I tried to run {desc_en}, but an error occurred."
    elif lc == "ja":
        msg = ja_msg
    else:
        desc_pt = _describe_approval_action(record, "pt")
        if is_note:
            msg = f'Tentei gravar a nota "{clean_fn}", mas ocorreu um erro na execução.'
        elif is_media:
            msg = f'Tentei abrir "{media_title}", mas não foi possível abrir o link.' if media_title else "Tentei abrir o link, mas ocorreu um erro no navegador."
        else:
            msg = f"Tentei executar {desc_pt}, mas ocorreu um erro."
    return {"message": msg, "tts_ja": ja_msg, "emotion": "worried"}
