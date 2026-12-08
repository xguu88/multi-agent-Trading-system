"""Review-only candidate; real runs preserve the original Planner prompt."""
def planner_real_prompt(snapshot):
    import json
    from models.llm_plan_schema import proposal_schema
    return ('只能选择给定Registry中注册的只读能力；不得创建工具、订单、权限或修改用户约束。'
            '依赖与执行权由服务器Guard决定。只输出JSON。\n'+json.dumps(proposal_schema(snapshot),ensure_ascii=False))
