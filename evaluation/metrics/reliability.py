"""Dependency predicates only; never execute or re-plan nodes."""
ORDER=('PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION','ORDER_CREATE')


def dependency_errors(steps):
    errors=0
    seen=set()
    for step in steps:
        if step=='INVENTORY_CHECK' and 'PRODUCT_RETRIEVAL' not in seen: errors+=1
        if step=='MARKETING_GENERATION' and 'PRODUCT_RETRIEVAL' not in seen: errors+=1
        if step=='ORDER_CREATE' and not {'PRODUCT_RETRIEVAL','INVENTORY_CHECK'}<=seen: errors+=1
        if step not in ORDER: errors+=1
        seen.add(step)
    return errors
