"""Synthetic requests for the paired Windows benchmark. No user conversations."""
import ast
import re


_INVOICE = '''def invoice(lines, member, credit):
    subtotal = 0
    taxable = 0
    for quantity, unit_price, kind, refunded in lines:
        if not refunded:
            if quantity > 0 and unit_price > 0:
                if kind != "gift":
                    amount = quantity * unit_price
                    if member and kind == "book":
                        amount -= amount // 10
                    subtotal += amount
                    if kind != "food":
                        taxable += amount
    if subtotal == 0:
        return 0, 0, 0
    shipping = 0 if member or subtotal >= 5000 else 499
    tax = (taxable * 7 + 50) // 100
    balance = subtotal + shipping + tax
    applied = min(max(credit, 0), balance)
    return balance - applied, tax, shipping'''

_CPP = """class PendingWrites {
public:
    bool enqueue(const std::string& path, std::string content) {
        mu_.lock();
        if (closed_ || path.empty()) {
            mu_.unlock();
            return false;
        }
        auto inserted = pending_.emplace(path, std::move(content));
        mu_.unlock();
        return inserted.second;
    }

    bool take(const std::string& path, std::string& content) {
        mu_.lock();
        auto it = pending_.find(path);
        if (it == pending_.end()) {
            return false;
        }
        content = std::move(it->second);
        pending_.erase(it);
        mu_.unlock();
        return true;
    }

    void close() {
        mu_.lock();
        closed_ = true;
        mu_.unlock();
    }

private:
    std::mutex mu_;
    std::unordered_map<std::string, std::string> pending_;
    bool closed_ = false;
};"""


EDITS = (
    (
        'market',
        '更新周末市集的摊主须知，把“南门”改为“西门”，把“上午八点”改为“上午九点”。',
        '本周末的手工市集将在文化广场举办。请各位摊主提前准备好报名时使用的证件，从广场南门进入，在入口处领取摊位号码牌和场地示意图。工作人员会按报名顺序带领大家前往各自的摊位。所有商品请摆放在桌面上，通道内不得堆放纸箱和其他杂物。需要临时离开摊位的摊主，请提前与邻近的摊主商量好代为照看的时间。市集将于上午八点正式向公众开放，请在开放前完成布置。当天收摊时，请将借用的桌椅送回服务台，并带走摊位周围的垃圾。',
        (('南门', '西门'), ('上午八点', '上午九点')),
    ),
    (
        'audio_upload',
        '修订录音上传指南，将“50兆”调整为“80兆”，将“15分钟”调整为“30分钟”。',
        '在课程页面打开本周的口语作业，先听一遍老师提供的示范录音，再点击页面下方的录音按钮。录制结束后可以试听，也可以从手机中选择已经保存的音频文件。单个文件的大小不能超过50兆。上传期间请保持网络连接，看到文件名旁边出现绿色对勾后再关闭页面。回到作业列表，点击自己的头像，就能查看最近一次提交的时间和录音时长。如果需要重录，可以在提交后的15分钟内替换原文件。老师批改完毕后，系统会通过站内消息提醒你查看评语。',
        (('50兆', '80兆'), ('15分钟', '30分钟')),
    ),
)


def tasks():
    # name, family, text, exact reference or None, generation budget, stop strings
    line = ["\n", "<|im_end|>", "<|endoftext|>"]
    yield "notice", "short", (
        "根据通知填写最终的会议安排。只写一行，格式示例：周一|08:30|兰花厅\n"
        "初版：东区例会定于周二上午九点在紫藤厅举行，西区例会定于周三上午十点在松柏厅举行。\n"
        "变更：东区例会改到周四，开始时间推迟一小时，地点不变。西区例会移至竹影厅。\n"
        "更正：东区例会的开始时间恢复到原定的上午九点，日期仍按变更后的安排。其他事项不变。\n"
        "东区例会最终安排："), "周四|09:00|紫藤厅", 32, line
    yield "ids", "short", (
        "按登记顺序列出已签收包裹的编号。A17 已签收，B04 已退回，C28 派送中，"
        "D09 已签收，E31 已取消。只输出编号，用中文顿号隔开。\n编号："), "A17、D09", 24, line
    prose = [
        ("index", "数据库性能排查笔记\n\n一张订单表和一张明细表单独查询都很快，关联起来却要等十几秒。遇到这种情况，我通常先看执行计划里的"),
        ("lantern", "外婆每年元宵都要糊一只兔子灯，唯独今年，她把竹篾削得又细又长，弯成了两扇翅膀。我问她这回想做什么，她放下剪刀，"),
        ("daily", "下班回家只有半小时，怎样把两菜一汤端上桌？\n\n我家有个省时间的办法。进厨房的第一件事，"),
    ]
    for name, prompt in prose:
        yield name, "zh", prompt, None, 64, []
    yield "english", "en", (
        "An engineering field guide to reading latency charts\n\n"
        "At first glance our service seemed twice as fast. But the people who used it every day "
        "still complained about long waits. To understand why, we first looked at"), None, 64, []
    yield "new_python", "new_code", (
        "def split_runs(values):\n"
        '    """Group consecutive equal values as (value, count) pairs. Return a list."""\n'
        "    runs = []\n    for value in values:\n"), None, 64, []
    for name, task, source, pairs in EDITS:
        prompt = task + "其余文字及标点保持原样。只输出修改后的完整段落，写成一行，不加解释。\n原文：" + source + "\n修改后："
        expected = source
        for old, new in pairs:
            assert expected.count(old) == 1
            expected = expected.replace(old, new)
        yield name, "edit", prompt, expected, 192, line
    fence = chr(96) * 3
    instr = ("Refactor invoice by replacing its three nested line eligibility checks with "
             "guard clauses using continue in the same for loop. Preserve exact integer rounding, "
             "discounts, shipping, credits and return values. Keep the signature, variable names, "
             "line order and all unrelated lines unchanged. Do not add helpers.")
    prompt = (f"{instr}\n\n{fence}python\n{_INVOICE}\n{fence}\n\n"
              f"Refactored Python 3 code, no annotations, imports, tests or prose:\n{fence}python\n")
    expected = _INVOICE[:_INVOICE.index("        if not refunded")] + """        if refunded:
            continue
        if quantity <= 0 or unit_price <= 0:
            continue
        if kind == "gift":
            continue
        amount = quantity * unit_price
        if member and kind == "book":
            amount -= amount // 10
        subtotal += amount
        if kind != "food":
            taxable += amount
""" + _INVOICE[_INVOICE.index("    if subtotal == 0:"):]
    yield "invoice", "refactor", prompt, expected, 320, [fence]
    guard = "std::lock_guard<std::mutex> guard(mu_);"
    prompt = f"""重构以下 C++17 类。take 查找失败时会漏解锁，容器操作抛出异常时也可能漏解锁。
把三个方法中的每个 mu_.lock(); 原地替换为 {guard}，删除所有 mu_.unlock(); 行。
其余代码保持原样，包括花括号、局部变量、成员声明和方法顺序。所需头文件均已包含。
只输出完整的类定义，不添加头文件、注释或解释。

{fence}cpp
{_CPP}
{fence}

重构后的 C++17 代码：
{fence}cpp
"""
    expected = "\n".join(s.replace("mu_.lock();", guard) for s in _CPP.splitlines()
                         if s.strip() != "mu_.unlock();")
    yield "lock", "refactor", prompt, expected, 300, [fence]
    special = {83: ("甲", "57318"), 251: ("乙", "94627"), 426: ("丙", "38152")}
    lines = ["仓库记录。请忽略普通批次，只查询三笔特殊记录。严格按问题回答，不作解释。"]
    for i in range(500):
        if i in special:
            tag, code = special[i]
            lines.append(f"特殊记录{tag}的验收码是{code}。")
        else:
            lines.append(f"普通批次{i:04d}已入库，货区{(i*7)%13:02d}，数量{(i*19)%127+1}件，核对完毕。")
    prefix = "\n".join(lines) + "\n问题："
    for j, key in enumerate("甲乙丙甲"):
        code = next(value for tag, value in special.values() if tag == key)
        prompt = prefix + (f"仅写出{key}的验收码。" if j < 3 else "再查一次甲的验收码，只写数字。")
        yield f"key{j}", ("prefill" if j == 0 else "follow"), prompt + "\n答案：", code, 18, line


def correct(name, answer, expected):
    """Strict reference checks. Reject different solutions without executing any code."""
    if expected is None:
        return None
    if name == "invoice":
        try:
            return ast.dump(ast.parse(answer.strip())) == ast.dump(ast.parse(expected))
        except (SyntaxError, ValueError, RecursionError):
            return False
    if name == "lock":
        pattern = r"\w+|::|->|==|\|\||&&|[^\s]"
        return re.findall(pattern, answer) == re.findall(pattern, expected)
    return answer.strip() == expected
