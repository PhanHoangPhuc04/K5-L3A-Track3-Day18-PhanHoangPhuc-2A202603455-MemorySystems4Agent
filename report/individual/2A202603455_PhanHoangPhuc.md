# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phan Hoàng Phúc
- MSSV: 2A202603455 (lớp L3A)
- Link repo và commit code đã chạy: https://github.com/PhanHoangPhuc04/K5-L3A-Track3-Day18-PhanHoangPhuc-2A202603455-MemorySystems4Agent; code chạy ra log ở commit `793235f` (code `lab/src/` không đổi từ `2c7f9aa`), log lưu ở commit kế tiếp.
- Môi trường: macOS 15.7.7 (arm64), Python 3.13.15, venv chỉ cài bộ offline (`pytest 8.4.2`, `python-dotenv 1.0.1`, `tabulate 0.9.0`).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                                   # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q                                    # toàn bộ: lab/results/pytest-all.txt
```

## Thiết kế CP1–CP3

**Ba lớp nhớ tách riêng.**

1. *Short-term (trong thread):* Baseline giữ `SessionState.messages` theo khoá `(user_id, thread_id)`; Advanced giữ recent messages trong `CompactMemoryManager`, cũng khoá theo user + thread. Hai user dùng trùng tên thread không thấy lịch sử của nhau. Counter công khai vẫn theo `thread_id` như interface.
2. *Persistent `User.md`:* `UserProfileStore` (`memory_store.py`) ghi `<state>/profiles/<user>/User.md`. Mỗi fact là một dòng `- <Nhãn>: <giá trị>`. `upsert_fact()` tìm dòng của field rồi thay bằng `edit_text()`, nên chỉ đúng dòng đó đổi và không sinh dòng trùng. `facts()` đọc ngược lại thành dict.
3. *Compact:* `CompactMemoryManager.append()` cộng token của summary và các message. Khi tổng vượt `threshold_tokens` và số message lớn hơn `keep_messages`, phần cũ được nén: summary cũ (truyền vào như message role `summary`) cùng các message bị cắt đi qua `summarize_messages()`. Chỉ khi thật sự có message cũ bị nén thì counter mới tăng.

**Estimator** (`estimate_tokens`): `ceil(len(text.strip())/4)`. Chuỗi trắng trả về 0. Hai agent, benchmark và test cùng dùng một hàm này.

**Đường dẫn user:** `path_for()` chỉ nhận ID khớp `[\w-]+(\.[\w-]+)*`. Các trường hợp `..`, `/`, `\`, `:` và chuỗi rỗng bị chặn bằng `ValueError`, sau đó còn kiểm tra thêm `resolve().is_relative_to(root)`. ID toàn chữ thường dùng nguyên tên thư mục. ID có chữ hoa hoặc Unicode được thêm hậu tố SHA-1 10 ký tự, nhờ vậy `Quang` và `quang` không dùng chung thư mục trên macOS/Windows (hai hệ này không phân biệt hoa thường).

**Trích fact** (`extract_profile_candidates`): tách câu bằng `split_sentences()`, rồi bỏ câu hỏi và câu yêu cầu nhắc lại (`is_question`: kết thúc bằng `?`, kết thúc bằng từ hỏi như "gì/đâu/không…", hoặc có cụm "nhắc lại giúp/tóm tắt về/bạn có biết…"). Mỗi field có một bộ trích riêng:

- Tên: từ viết hoa đứng sau "tên (mình) (là)". Bỏ qua trường hợp từ đứng trước "tên" là một danh từ khác, ví dụ "corgi tên Bơ".
- Nơi ở: câu được tách thành mệnh đề theo dấu `, ; :` và các từ nối "chứ/nhưng/dù/thay vì/trong khi". Mệnh đề có tín hiệu phủ định hoặc nhiễu ("không còn", "chỉ là", "đi họp", "bay ra", "công tác", "đùa", "lúc đầu", "trước đó", "cũ", "nhắc"…) bị loại. Địa danh chỉ được chọn khi đứng sau một từ chỉ nơi ở ("ở/sống/chuyển/sang/tại"). Mẫu "từ X sang Y" lấy Y. Câu điều kiện bắt đầu bằng "Nếu…" bị bỏ.
- Nghề: chức danh dạng `… engineer/developer/manager/…` hoặc "làm/là + giáo viên/bác sĩ…", áp cùng luật mệnh đề phủ định như nơi ở.
- Style trả lời: câu phải có đủ ba thành phần: từ chỉ cách trả lời ("trả lời/giải thích/style"), động từ mong muốn ("muốn/hãy/ưu tiên/giữ") và từ mô tả ("ngắn/gọn/bullet/ví dụ/trade-off…").
- Sở thích ("mình thích…", "quan tâm đến…"), đồ uống, món ăn, thú cưng: mỗi field một mẫu câu riêng.

**Correction:** field đơn như tên, nơi ở, nghề, đồ uống, món ăn, thú cưng bị *ghi đè* bằng giá trị mới. Field danh sách thì cộng dồn có giới hạn và giá trị mới nhất nằm cuối: sở thích tối đa 8, style tối đa 3. Câu có "đổi style/từ giờ/thay vì" sẽ xoá danh sách style cũ. Vì `User.md` chỉ giữ giá trị hiện tại nên câu trả lời không thể liệt kê cả nơi ở cũ lẫn mới.

**Advanced** (`agent_advanced.py`, `_reply_offline`) chạy đúng thứ tự: trích fact và lọc theo `confidence_threshold`, ghi `User.md`, append user vào compact, đo prompt, sinh response từ `User.md`, append assistant, cộng counter. Prompt mỗi lượt gồm `User.md`, summary và recent messages; recent đã chứa message hiện tại nên message này chỉ được đếm một lần. Response offline (`answer_from_facts`) nhận diện field được hỏi qua từ khoá ("tên", "ở đâu", "nghề", "style", "đồ uống", "món", "nuôi"…) và chỉ nêu giá trị hiện tại của các field đó. Hàm này không đọc `expected_contains`.

**Baseline** dùng *cùng* extractor và cùng hàm trả lời, nhưng chỉ đọc message của thread hiện tại. Vì vậy chênh lệch giữa hai agent chỉ đến từ phạm vi nhớ, không đến từ khác biệt về "độ thông minh". Baseline không tạo `User.md`, `memory_file_size = 0`.

## Hai bảng benchmark CP4

Log: `lab/results/benchmark.txt` (lần 1) và `lab/results/benchmark-run2.txt` (lần 2). `diff` hai file không ra khác biệt nào, nghĩa là kết quả lặp lại được khi chạy từ state sạch. Config mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`, `confidence_threshold=0.7`.

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2250 |                     10054 |                      0 |             1      |                       0 |             0 |
| Advanced |                2440 |                     22852 |                      1 |             4.9286 |                     651 |             0 |

**Long-context stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2611 |                     21872 |                      0 |             1      |                       0 |             0 |
| Advanced |                2746 |                      9381 |                      1 |             4.3333 |                     564 |            11 |

**Cách tính.**

- Recall (`recall_points`): chuẩn hoá NFC rồi `casefold()` trước khi so khớp. Có đủ mọi chuỗi kỳ vọng được 1, có một phần được 0.5, không có chuỗi nào được 0, `expected` rỗng được 0. Điểm cuối là trung bình qua các câu.
- Quality (`heuristic_quality`, thang 0–5): `3 × recall + 1` (nếu trả lời 1–60 từ, ứng với yêu cầu ngắn gọn của người dùng trong data) `+ 1` (nếu không rào đón kiểu "chưa có thông tin/không biết"). Trả lời rỗng được 0. Đây chỉ là heuristic chuỗi, không phải đánh giá ngữ nghĩa của model.
- Token: "Agent tokens only" là tổng `estimate(user) + estimate(assistant)` của mọi lượt, gồm cả lượt recall. "Prompt tokens processed" là tổng context thực sự dùng ở từng lượt. Compaction cộng trên mọi training thread và recall thread.
- Memory growth: tổng kích thước `User.md` của các user trong suite, lấy sau trừ trước.

**Giao thức** (`run_agent_benchmark`, `run_suite`): mỗi agent của mỗi suite nhận một `TemporaryDirectory` mới, tạo config bằng `dataclasses.replace(state_dir=…)` và khởi tạo agent mới với `force_offline=True`. Training mỗi conversation chạy trong thread `<id>::train`. Ngay sau đó, mỗi câu recall chạy trong thread mới `<id>::recall-k`. Hồ sơ được giữ qua các conversation trong cùng suite. Test spy `test_benchmark_protocol_uses_fresh_recall_and_counts_all_threads` pass.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt recall 1.0 ở cả hai suite vì câu trả lời được sinh từ `User.md` trên đĩa. Test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` đều tạo `AdvancedAgent` mới từ cùng `state_dir` rồi hỏi ở một thread chưa dùng. Baseline đạt recall 0 vì mỗi câu recall mở thread mới. Quality của Baseline bằng 1.0 chỉ nhờ trả lời ngắn; nó không đạt điểm recall nào.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard).** Advanced xử lý 22852 prompt token, còn Baseline 10054 (gấp khoảng 2,27 lần). Mỗi lượt Advanced phải mang theo cả `User.md`, đến cuối suite file này là 651 byte, tức khoảng 170 token theo estimator. Trong khi đó mỗi thread Standard chỉ có 10–11 lượt ngắn, lịch sử Baseline chưa kịp phình và chưa thread nào vượt ngưỡng 600 token, nên compaction bằng 0. Cái giá đổi lại là recall: 0 lên 1. Agent tokens cũng tăng nhẹ (2250 lên 2440) vì câu trả lời recall của Advanced chứa fact, dài hơn câu "Chưa có thông tin…" của Baseline.

**Compact ở thread dài (Stress).** Ở đây Advanced giảm prompt load 57% (21872 xuống 9381) nhờ 11 lần compact. Lịch sử của Baseline tăng tuyến tính theo lượt nên tổng prompt tăng theo bình phương số lượt. Advanced chỉ mang khoảng ≤ 600 token gồm summary và 4 message gần nhất, cộng thêm `User.md`. Summary cuối của training thread giữ đúng dòng `Fact: Tên=DũngCT Stress | Nơi ở hiện tại=Đà Nẵng | Nghề nghiệp hiện tại=MLOps engineer | …` qua 11 lần nén. Test `test_compact_reduces_prompt_load_on_long_thread` (cá nhân) cho thấy prompt Advanced nhỏ hơn một nửa Baseline, prompt mỗi lượt bị chặn dưới 2 lần ngưỡng, và sau compact vẫn trả lời đúng tên đã nói ở lượt đầu.

**Rủi ro và giới hạn.**

- *Memory growth là chi phí thật.* 651 byte được cộng vào mọi lượt. Danh sách sở thích đã lẫn mục không phải kỹ thuật như "cà phê sữa đá" hay "chạy bộ", trong khi nhãn field lại là "Mối quan tâm kỹ thuật". Style giữ tới 3 đoạn dài nên câu trả lời stress Q1/Q3 vượt 60 từ, kéo quality stress xuống 4.33.
- *Summary mất nội dung.* Ghi chú trong summary chỉ giữ câu đầu (≤ 14 từ) của 6 message gần nhất. Các ý trừu tượng của chuỗi tin (readiness, externality, uncertainty, efficiency) không còn sau compact. Fact ổn định được giữ, nhưng ngữ cảnh chủ đề thì không.
- *Fact sai.* Extractor dựa trên luật và từ khoá tiếng Việt. Câu nói khác mẫu, ví dụ địa danh ngoài `KNOWN_LOCATIONS`, nghề không có hậu tố tiếng Anh, hay phủ định kiểu "hết ở", có thể bị bỏ sót hoặc hiểu sai. Một fact sai một khi đã vào `User.md` sẽ đi theo người dùng qua mọi phiên.
- *So khớp chuỗi.* Recall chỉ kiểm tra có chuỗi đúng trong câu trả lời; nếu câu trả lời liệt kê cả giá trị cũ thì vẫn có thể đạt điểm. Thiết kế "chỉ nêu giá trị hiện tại" cùng các test có assert `not in` bù lại một phần. Token là ước lượng `ký tự/4`, không phải hoá đơn API.

**Bốn test cá nhân và ca ngoài dataset** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`: 6 passed). Các test dùng tên, địa danh và nghề không có trong dataset (Thu Hà, Cần Thơ, Vũng Tàu, Đà Lạt, data analyst, Singapore công tác, product designer nói đùa):

1. `test_user_markdown_read_write_edit`: đọc user chưa có hồ sơ; edit chỉ thay đúng lần đầu; edit không tìm thấy trả False và file giữ nguyên; `file_size` tính theo byte UTF-8; `upsert_fact` correction không tạo dòng trùng; `Quang` và `quang` khác file; 6 ID nguy hiểm bị `ValueError`.
2. `test_compact_trigger`: chưa vượt ngưỡng thì không compact; vượt ngưỡng thì có ≥ 2 lần compact; recent giữ nguyên văn và đúng thứ tự; summary giữ "Thu Hà/Cần Thơ" từ lượt đầu và ngắn hơn phần lịch sử bị thay; thread khác có counter 0.
3. `test_cross_session_recall`: tạo lại instance rồi hỏi ở thread mới vẫn nhớ; câu trả lời không chứa nơi công tác, nghề nói đùa hay dữ liệu của user khác; correction Cần Thơ sang Đà Lạt ở phiên sau làm giá trị cũ biến mất khỏi câu trả lời; Baseline nhớ trong thread cũ và quên ở thread mới.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; prompt Advanced nhỏ hơn 1/2 Baseline; prompt mỗi lượt bị chặn; fact đầu thread vẫn trả lời được.

Thêm `test_bonus_confidence_threshold` (2 ca) cho bonus B1.

*Kiểm tra test có bắt lỗi:* tôi lần lượt cài 4 lỗi cố ý vào code rồi chạy lại test cá nhân, sau đó khôi phục bằng `git checkout`. Kết quả: (M1) Baseline dùng chung một thread cho mọi lượt làm 1 test fail; (M2) compact bỏ summary cũ làm 1 test fail; (M3) Advanced không đọc `User.md` làm 2 test fail; (M4) bỏ luật phủ định khi trích nghề làm 1 test fail.

**Một lỗi tìm được khi chạy trên dataset.** Lần chạy đầu, ca conv-03 trả lời "Nơi ở hiện tại: Đà Nẵng" dù người dùng đã đính chính sang Huế. Lần theo `extract_profile_candidates` thì thấy câu "giờ mình đang ở Huế chứ không còn ở Đà Nẵng" bị tách thành `['giờ mình đang ở Huế', 'chứ không', 'còn ở Đà Nẵng…']`. Nguyên nhân là "còn" nằm trong danh sách từ nối dùng để tách mệnh đề, nên cụm phủ định "không còn" bị cắt đôi; mệnh đề cuối mất tín hiệu phủ định và Đà Nẵng ghi đè Huế. Tôi bỏ "còn" khỏi `_CLAUSE_SPLIT`; ca "làm MLOps engineer chứ không còn là backend engineer" (conv-09) cũng hết sai theo. Cùng đợt đó tôi sửa thêm hai lỗi: "đây là phần sinh viên học được" bị hiểu thành nghề "sinh viên" (nay nghề tiếng Việt bắt buộc đứng ngay sau "làm/là/sang"), và "Nhắc lại style trả lời…" không được nhận là câu yêu cầu. Sau khi sửa, cả 17 câu recall của hai suite đạt đủ điểm; test `test_correction_questions_and_noise` cùng test cá nhân số 3 bao phủ lại kiểu lỗi này.

## Bonus và tự đánh giá

- **B1 — Confidence threshold (có làm).** Mỗi candidate mang `confidence`: câu khẳng định trực tiếp được 0.9; câu rào đón ("hình như/có lẽ/chắc là/dự định/đang cân nhắc…") được 0.4. Advanced chỉ ghi fact có confidence ≥ `config.confidence_threshold`. Đối chứng trong `test_bonus_confidence_threshold`: cùng chuỗi "Mình đang sống ở Cần Thơ." rồi "Hình như tháng sau mình chuyển ra Đà Lạt sống.", với ngưỡng 0.7 hồ sơ giữ Cần Thơ, với ngưỡng 0.3 hồ sơ thành Đà Lạt. Lợi ích là tin đồn hay dự định không ghi đè fact thật. Rủi ro là người dùng nói rào đón nhưng là thật thì fact bị bỏ lỡ; danh sách từ rào đón cũng có thể bắt nhầm.
- **B2 — Memory decay:** không thực hiện.
- **B3 — Live mode: có code nhưng chưa chạy được, không tự nhận điểm.** `_maybe_build_langchain_agent()` của cả hai agent dùng `build_chat_model(self.config.model)`. Advanced đưa `User.md` và summary vào system prompt, recent messages vào lịch sử. `benchmark.py --live` chạy cùng giao thức. Tôi cài dependency live trong một venv riêng ngoài repo, nhưng API key OpenAI có trong máy là giá trị mẫu, API trả về 401, nên không có log live và chưa có phép so sánh offline/live. Core không cần key.

Tự chấm phần bắt buộc: C1 5, C2 10, C3 15, C4 10, C5 15, C6 10, C7 10, C8 10, C9 5, C10 10, tổng **100/100**. Đây là tự đánh giá dựa trên test và log; điểm chính thức do TA chấm. Bonus: B1 +3, B2 0, B3 0, tổng **3/10**. Phần còn thiếu: chưa có decay, chưa có log live.

## AI, tài liệu tham khảo và khó khăn

- **AI:** dùng Claude (Claude Code) để gợi ý cấu trúc code, luật trích fact tiếng Việt và khung báo cáo. Mọi số liệu trong báo cáo lấy từ log chạy thật trong `lab/results/`. Tôi tự chạy kiểm chứng: autograder 27 passed, test cá nhân 6 passed, toàn bộ 53 passed, `check_frozen` OK 39/39, hai lần benchmark cho kết quả giống hệt nhau, cộng phép thử 4 lỗi cố ý ở trên.
- **Tài liệu:** `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md` của đề; helper `vi_text.py` (`split_sentences`, `find_known_locations`, `normalize_text`); tài liệu Python `re`, `pathlib.Path.is_relative_to`, `dataclasses.replace`, `tempfile.TemporaryDirectory`.
- **Khó khăn và quyết định:** (1) Phân biệt nơi ở với nơi đi họp hay câu đùa mà không viết luật riêng cho từng câu của dataset. Tôi chọn cách tách mệnh đề, loại mệnh đề có tín hiệu phủ định, rồi bắt buộc có từ chỉ nơi ở đứng trước địa danh. (2) Cho Baseline dùng chung extractor và hàm trả lời với Advanced để phép so sánh công bằng, chỉ khác phạm vi nhớ. (3) Chấp nhận Advanced tốn prompt hơn ở hội thoại ngắn: đó là trade-off thật giữa recall và token, không phải lỗi cần giấu.
