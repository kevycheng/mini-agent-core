# Building a New Agent on `mini-agent-core` (SOP)

這份指南給想基於 `mini-agent-core` 打造自己專屬 AI Agent 的開發者（不論新手或老手）。核心原則只有一句：

> **把 `mini-agent-core` 當作不動的引擎套件，不要 fork 或改它；你的新 Agent 是一個獨立專案，只專心寫「專屬工具、提示詞、資料層、入口介面」四塊。**

---

## 1. 先懂分層：主機本體 vs. 工具卡匣

你可以把架構想成遊戲主機與卡匣：

| 層級 | 誰負責 | 包含內容 |
|---|---|---|
| **引擎層（不動）** | `mini-agent-core` | 多輪 Tool Calling 迴圈、多模型 Fallback、Context 兩階段壓縮、Loop Guard、Session 儲存、插話導航（steering）、安全確認回呼 |
| **應用層（你要寫的）** | 你的新 Agent 專案 | 領域專屬工具（2～5 個）、系統提示詞、資料存放（SQLite / JSON）、使用者介面（Web / 桌面 / LINE / CLI） |

**內建的 6 個寫碼工具（`read / write / edit / bash / glob / grep`）用不到怎麼辦？**
完全沒關係。呼叫 `run_agent_turn(..., allowed_tools=["你的工具A", "你的工具B"])` 時，未列在白名單裡的內建工具**連 Schema 都不會送給 LLM**——既省 Token，也不會暴露任何本機檔案或終端機權限。

---

## 2. 標準 5 步起手式 SOP

### Step 1：開一個獨立的新專案並依賴 Core

不要從 `mini-agent-core` 建分支，直接開新資料夾並以 editable 模式安裝 core：

```bash
mkdir my-ledger-agent && cd my-ledger-agent
pip install -e ../mini-agent-core
```

推薦的極簡目錄結構（一開始只要 4 塊，別過度設計）：

```text
my-ledger-agent/
├── prompt.md        # 角色定位、規則、輸出格式
├── tools.py         # 2~5 個領域專屬工具（向 ExtensionRegistry 註冊）
├── store.py         # 本專案自己的資料讀寫（SQLite 或 JSON）
├── app.py           # 組裝 core + 註冊工具 + 入口（CLI / Web / Bot）
└── tests/           # 假 LLM + tempfile 單元測試
```

### Step 2：先訂死「最小可用工具集（MVP Tools）」與安全紅線

第一版不要塞 20 個工具，**3 個核心工具**通常就足夠跑通完整場景：
1. **寫入類**：例如記帳的 `add_expense(amount, category, note)`
2. **查詢／統計類**：例如 `query_expenses(month)`
3. **外部查詢或匯出類**：例如 `export_report(month)`

同時先劃好安全紅線：
- **唯讀查詢**：直接執行。
- **不可逆動作**（刪除資料、覆寫檔案、對外寄信／下單）：透過 `ask_user_callback` 要求人工確認，逾時或取消一律 fail-closed 拒絕。
- **絕不讓 LLM 透過工具參數指定安全設定**（工作區路徑、允許的工具清單、是否自動放行等）。

### Step 3：寫短而精準的系統提示詞（`prompt.md`）

工具只有 3～5 個時，提示詞不需要上萬字，寫清三件事就好：
1. **你是誰、服務誰**（例如：個人記帳管家）。
2. **什麼時候一定要呼叫工具**（例如：凡涉及金額紀錄與統計，一律呼叫工具，禁止憑空心算或捏造數據）。
3. **輸出風格**（例如：先給結論與總金額，再條列明細）。

### Step 4：依生活場景挑入口介面

一般使用者不會為了記帳開終端機，入口要配合真實使用情境：
- **隨手型**（記帳、冰箱主廚、提醒秘書）→ 手機友善 Web 介面（走 Tailscale 內網）或 LINE / Telegram Bot。
- **拖檔型**（合約排雷、照片整理、旅遊規劃）→ 本機 Web 或桌面視窗（方便拖放 PDF 與圖片）。
- **自動化／排程型**（每日晨報、定期檢查）→ CLI 單次執行（搭配排程器）。

### Step 5：先用「假 LLM + 暫存目錄」測通核心，再接真模型

開發順序建議固定為：
1. 用 `unittest.mock.patch` 替換 `mini_agent._request_completion_with_fallback`（或 `run_agent_turn`），不花 API 費用就能驗證：工具呼叫順序、資料是否正確寫進暫存目錄、非白名單工具是否被擋掉。
2. 單元測試全綠後，再填入 `.env` 接真模型實測體感與微調 `prompt.md`。

---

## 3. 最小可跑程式碼範例（30 行建立「記帳管家」）

下面示範如何引用 `mini-agent-core`、**完全停用內建檔案／bash 工具**、只掛載兩個自訂工具：

```python
from pathlib import Path
from extensions import ExtensionContext, ExtensionRegistry
from mini_agent import create_client, load_config, run_agent_turn

# 1. 準備你的工具卡匣
LEDGER: list[dict] = []
registry = ExtensionRegistry()

def add_expense(args: dict, ctx: ExtensionContext) -> str:
    item = {
        "amount": float(args["amount"]),
        "category": str(args.get("category") or "其他"),
        "note": str(args.get("note") or ""),
    }
    LEDGER.append(item)
    return f"已記錄：{item['category']} {item['amount']} 元（{item['note']}）"

def query_summary(args: dict, ctx: ExtensionContext) -> str:
    total = sum(x["amount"] for x in LEDGER)
    return f"目前共 {len(LEDGER)} 筆，總計 {total:.0f} 元。"

registry.register_tool(
    name="add_expense",
    description="新增一筆支出紀錄。",
    parameters={
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "category": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["amount"],
    },
    handler=add_expense,
)
registry.register_tool(
    name="query_summary",
    description="查詢目前總支出筆數與總金額。",
    parameters={"type": "object", "properties": {}, "required": []},
    handler=query_summary,
)

# 2. 啟動核心迴圈（allowed_tools 只放自訂工具，內建 6 工具全部關閉）
cfg = load_config()
client = create_client(cfg["api_key"], cfg["base_url"])
messages = [
    {"role": "system", "content": "你是個人記帳管家。記錄或查詢支出時一律呼叫工具，不要自行心算。"},
    {"role": "user", "content": "幫我記一筆午餐 180 元，然後告訴我目前總共花多少。"},
]

reply, messages, _ = run_agent_turn(
    messages,
    client=client,
    model=cfg["model"],
    allowed_tools=["add_expense", "query_summary"],
    extensions=registry,
    workspace_root=Path.cwd(),
)
print(reply)
```

---

## 4. 下次開新 Session 的標準開案 Prompt（直接複製使用）

無論你是小白想請 AI 幫你從零建起，還是老手想快速拉出骨架，開新對話時直接填寫下面四項貼上即可：

```text
我要以 mini-agent-core（pip install -e ../mini-agent-core）為基底建立一個新的獨立 Agent，不可修改 mini-agent-core。

1. 產品定位：（例如：發票與記帳管家 / 租屋合約排雷翻譯官 / 旅遊行程規劃師）
2. 入口介面：（例如：手機友善 Web 介面 / 桌面視窗 / LINE Bot / CLI）
3. 核心工具：（列出 2~5 個自訂工具，並說明是否停用內建 read/write/edit/bash 工具）
4. 資料儲存：（例如：本機 SQLite ./data/app.db 或純記憶體）

硬性原則：
- 安全預設 fail-closed，不可逆操作需經 ask_user_callback 確認。
- 附帶零網路呼叫的 unittest（用 tempfile 與 mock LLM）。

請先提出極簡目錄結構、工具 Schema 與安全邊界，確認後再開始寫程式。
```

---

## 5. 什麼時候才該改 `mini-agent-core`？

| 需求類型 | 放哪裡 |
|---|---|
| 某個 Agent 專屬的工具、人設、資料庫、畫面、排程 | **放新 Agent 自己的 repo** |
| 所有 Agent 共用的迴圈能力、新模型協議、安全護欄強化、Bug 修正 | **才放進 `mini-agent-core`** |
