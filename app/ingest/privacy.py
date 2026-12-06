"""入库前的隐私处理。

原则：去掉个人联系方式，保留机构联系方式（学生需要知道该找谁）。
- 私人邮箱（gmail、hotmail……）替换成占位符；学校、政府、CROUS 等机构邮箱保留。
- 电话号码**不自动处理**：试过用正则屏蔽手机号，结果会把安全须知里的校园紧急值班电话（06 开头）也删掉，
  还会把"邮编 + 电话"误认成国际号码。个人电话改用下面的 SKIP_PAGES 按页去掉。
"""
import re

PERSONAL_EMAIL = re.compile(
    r"[\w.+-]+@(?:gmail|googlemail|hotmail|yahoo|outlook|icloud|live|free|orange|laposte|wanadoo|qq|163|126)\.[a-z.]+",
    re.IGNORECASE,
)

# 含个人联系方式的页面，入库时整页跳过。{doc_id: {页码}}
SKIP_PAGES: dict[str, set[int]] = {
    "cl-146": {2},   # 供应链方向讲义：第 2 页是讲师的私人电话和邮箱
}


def scrub(text: str) -> str:
    return PERSONAL_EMAIL.sub("[email personnel masqué]", text)
