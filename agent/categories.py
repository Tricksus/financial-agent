import yaml

from .config import CATEGORIES_PATH


def load_categories(path=None):
    with open(path or CATEGORIES_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("categories", []), data.get("income", [])


def tree_lines(tree):
    return "\n".join(
        f"- {c['name']}: " + "; ".join(c.get("subcategories", []))
        for c in tree
    )


def validate_assignment(tree, category, subcategory):
    names = {c["name"]: c.get("subcategories", []) for c in tree}
    if category not in names:
        return None
    subs = names[category]
    if subcategory in subs:
        return category, subcategory
    if "Разное" in subs:
        return category, "Разное"
    if subs:
        return category, subs[0]
    return category, "Разное"
