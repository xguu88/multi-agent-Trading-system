"""Ground truth declared from catalog tags BEFORE running retrieval."""
import json
from pathlib import Path

GROUPS = [
    (["P016", "P017", "P018"], "拍照/影像/人像标签；不证明未提供的夜景、防抖参数", [
        "给孩子拍照比较清楚的手机", "晚上拍娃清楚", "想记录家人成长的瞬间", "希望把人物的样子记录得漂亮", "预算有限但希望拍照不错"]),
    (["P003", "P004"], "耳机/降噪标签", [
        "想找个声音沉浸感强的耳机", "地铁太吵听不清歌", "想在通勤路上隔绝周围杂音", "戴在耳朵上安静听音乐", "嘈杂环境听播客用什么"]),
    (["P007", "P012"], "快充标签", [
        "电量没了希望尽快补满", "赶着出门想快点给设备补电", "找一个给数码设备供电的东西", "不用等很久就能继续用手机", "希望缩短插电等待的时间"]),
    (["P005", "P009", "P010"], "办公标签；续航未提供", [
        "办公用、续航好一点的设备", "想改善日常处理工作的体验", "上班用的数码设备", "需要辅助日常文档工作的产品", "让工作台用起来更舒服"]),
    (["P007", "P014"], "便携标签；重量数值未提供", [
        "适合经常出差用的轻便设备", "适合旅行携带的产品", "出门不想带太笨重的东西", "放包里带走的数码产品", "经常出门想找方便携带的设备"]),
    (["P011"], "存储/SSD/高速标签", [
        "电脑装不下文件了", "想给电脑增加保存资料的空间", "大量视频素材需要地方存放", "游戏安装空间不够了想扩容", "想买读写快的存储设备"]),
    (["P008", "P015"], "游戏标签", [
        "下班后想玩几局放松", "想要能玩电子游戏的设备", "周末在家打游戏用的产品", "用来游玩而不是工作的数码产品", "喜欢游戏娱乐买什么"]),
    (["P013"], "运动/健康标签", [
        "锻炼时戴在身上的数码产品", "想关注运动和身体状态", "跑步健身时适合使用什么", "希望日常佩戴关注健康", "喜欢运动的朋友送什么设备"]),
]


def main():
    cases = []
    for ids, evidence, queries in GROUPS:
        for query in queries:
            cases.append({"id": f"rag_{len(cases)+1:03d}", "query": query,
                          "relevant_product_ids": ids, "evidence": evidence,
                          "split": "development" if len(cases) % 5 == 0 else "evaluation"})
    for query, ids in [("5000以内拍娃用的手机", ["P016", "P017", "P018"]),
                       ("2000以内隔绝杂音的耳机", ["P003"]),
                       ("500以内给设备快速补电", ["P007", "P012"]),
                       ("1200以内存储资料的硬盘", ["P011"]),
                       ("3000以内玩游戏的游戏机", ["P015"]),
                       ("100以内手机", []), ("100以内耳机", []),
                       ("100以内固态硬盘", []), ("100以内平板", []), ("100以内无人机", [])]:
        cases.append({"id": f"rag_{len(cases)+1:03d}", "query": query,
                      "relevant_product_ids": ids, "evidence": "catalog tags plus explicit budget/category",
                      "split": "evaluation"})
    root = Path(__file__).resolve().parents[1]
    path = root / 'evaluation/datasets/rag_retrieval_benchmark.json'
    if path.exists():
        raise FileExistsError("Dataset is frozen; do not regenerate after observing retrieval")
    path.write_text(json.dumps({"version": "rag_v1", "cases": cases,
        "limits": "18 small-catalog products; relevance describes broad use, not unprovided specs; no synthetic catalog"}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
