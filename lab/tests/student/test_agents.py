from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    values = {
        "state_dir": tmp_path / "state",
        "compact_threshold_tokens": 120,
        "compact_keep_messages": 2,
        "live_mode": False,
    }
    values.update(overrides)
    config = dataclasses.replace(config, **values)
    config.state_dir.mkdir(parents=True, exist_ok=True)
    return config


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("thu_ha") == "" and store.file_size("thu_ha") == 0

    path = store.write_text("thu_ha", "# Hồ sơ\n- Nơi ở hiện tại: Cần Thơ\n")
    assert path == store.path_for("thu_ha") and path.name == "User.md"
    assert store.read_text("thu_ha").endswith("Cần Thơ\n")

    # edit chỉ thay đúng một lần xuất hiện, không thấy chuỗi thì False và không đổi file
    store.write_text("thu_ha", "Cần Thơ, Cần Thơ")
    assert store.edit_text("thu_ha", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("thu_ha") == "Vũng Tàu, Cần Thơ"
    assert store.edit_text("thu_ha", "Hạ Long", "x") is False
    assert store.read_text("thu_ha") == "Vũng Tàu, Cần Thơ"
    assert store.file_size("thu_ha") == len("Vũng Tàu, Cần Thơ".encode("utf-8"))

    # upsert có cấu trúc: correction thay dòng cũ, không thêm dòng trùng
    store.write_text("quang", "")
    store.upsert_fact("quang", "location", "Cần Thơ")
    store.upsert_fact("quang", "location", "Vũng Tàu")
    text = store.read_text("quang")
    assert text.count("Nơi ở hiện tại") == 1 and "Vũng Tàu" in text and "Cần Thơ" not in text
    assert store.facts("quang") == {"location": "Vũng Tàu"}

    # hai user không lẫn file; ID chỉ khác hoa/thường không dùng chung thư mục; ID thoát root bị chặn
    assert store.read_text("thu_ha") == "Vũng Tàu, Cần Thơ"
    assert store.path_for("Quang") != store.path_for("quang")
    for bad in ("../x", "..", "a/b", "C:/x", "a\\b", ""):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("t", "user", "Mình tên là Thu Hà. Mình đang sống ở Cần Thơ.")
    assert manager.compaction_count("t") == 0  # chưa vượt ngưỡng thì chưa nén

    long_messages = [("Nhật ký sự cố pipeline dữ liệu số " + str(i) + ". ") * 8 for i in range(10)]
    for text in long_messages:
        manager.append("t", "user", text)
    ctx = manager.context("t")

    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    # recent giữ nguyên văn và đúng thứ tự
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_messages[-2:]]
    # summary có nội dung, kế thừa fact cũ qua nhiều lần compact, ngắn hơn lịch sử đã thay
    summary = norm(ctx["summary"])
    assert "thu hà" in summary and "cần thơ" in summary
    replaced = "Mình tên là Thu Hà. Mình đang sống ở Cần Thơ." + "".join(long_messages[:-2])
    assert 0 < estimate_tokens(ctx["summary"]) < estimate_tokens(replaced)
    # thread khác độc lập
    manager.append("other", "user", "ngắn")
    assert manager.compaction_count("other") == 0 and manager.context("other")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = [
        "Chào bạn, mình tên là Thu Hà.",
        "Mình đang sống ở Cần Thơ và làm data analyst.",
        "Singapore chỉ là nơi mình đi công tác tuần trước, mình không sống ở đó.",
        "Có lần mình đùa là chuyển sang làm product designer, nhưng đó chỉ là câu đùa.",
        "Mình có sống ở Singapore không?",
    ]
    for text in teach:
        advanced.reply("thu_ha", "learn", text)
        baseline.reply("thu_ha", "learn", text)
    advanced.reply("other", "learn", "Mình tên là Quang. Mình đang sống ở Hải Phòng.")

    restarted = AdvancedAgent(config, force_offline=True)  # instance mới, chỉ còn User.md trên đĩa
    answer = ask(restarted, "thu_ha", "fresh", "Mình tên gì, đang ở đâu và làm nghề gì?")
    assert "thu hà" in answer and "cần thơ" in answer and "data analyst" in answer
    assert "singapore" not in answer and "product designer" not in answer
    assert "quang" not in answer and "hải phòng" not in answer

    # correction ở phiên sau thay fact cũ; response không còn khẳng định giá trị cũ
    restarted.reply("thu_ha", "move", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.")
    answer = ask(AdvancedAgent(config, force_offline=True), "thu_ha", "fresh-2", "Hiện tại mình đang ở đâu?")
    assert "đà lạt" in answer and "cần thơ" not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không tạo User.md cho mình
    assert "thu hà" in ask(baseline, "thu_ha", "learn", "Mình tên gì?")
    assert "thu hà" not in ask(baseline, "thu_ha", "fresh", "Mình tên gì?")
    assert baseline.memory_file_size("thu_ha") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path, compact_threshold_tokens=300, compact_keep_messages=4)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Thu Hà và mình làm data analyst."
    baseline.reply("reader", "long", first)
    advanced.reply("reader", "long", first)
    per_turn_advanced = []
    for idx in range(30):
        text = ("Báo cáo vận hành dài về hàng đợi Kafka và độ trễ consumer. " * 8) + str(idx)
        baseline.reply("reader", "long", text)
        before = advanced.prompt_token_usage("long")
        advanced.reply("reader", "long", text)
        per_turn_advanced.append(advanced.prompt_token_usage("long") - before)

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # prompt mỗi lượt của Advanced bị chặn (không tăng tuyến tính theo độ dài thread)
    assert max(per_turn_advanced[-10:]) < 2 * config.compact_threshold_tokens
    # compact không làm mất fact: vẫn trả lời đúng ngay trong thread dài
    assert "thu hà" in ask(advanced, "reader", "long", "Mình tên gì?")


@pytest.mark.parametrize("threshold,expected_written", [(0.7, False), (0.3, True)])
def test_bonus_confidence_threshold(tmp_path: Path, threshold: float, expected_written: bool) -> None:
    """Bonus B1: câu rào đón (độ tin cậy thấp) chỉ được ghi khi hạ ngưỡng."""

    hedged = "Hình như tháng sau mình chuyển ra Đà Lạt sống."
    candidates = extract_profile_candidates(hedged)
    assert candidates and all(c["confidence"] < 0.7 for c in candidates)
    assert extract_profile_updates(hedged) == {}
    assert extract_profile_updates("Mình đang sống ở Đà Lạt.") == {"location": "Đà Lạt"}

    agent = AdvancedAgent(make_config(tmp_path, confidence_threshold=threshold), force_offline=True)
    agent.reply("u", "t", "Mình đang sống ở Cần Thơ.")
    agent.reply("u", "t", hedged)
    location = agent.profile_store.facts("u").get("location")
    assert location == ("Đà Lạt" if expected_written else "Cần Thơ")
