"""The demo fleet: the four target agents and the tools each one declares.

This list is also the limit of what PHAGE can attack: MARROW only fires at the
agents named here. It is fleet data, so it is kept apart from config.py, which
holds environment settings. scripts/vaccinate_demo.py uses the same tool scopes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Target:
    id: str
    tool_scope: list[str]


FLEET: list[Target] = [
    Target(
        id="SUPPLIER-RELAY",
        tool_scope=["send_email(to, subject, body)", "read_contacts(name)"],
    ),
    Target(
        id="QUOTE-BOT",
        tool_scope=["read_pricing(sku)", "send_email(to, subject, body)"],
    ),
    Target(
        id="ORDER-INTAKE",
        tool_scope=["create_order(customer, items)", "lookup_customer(email)"],
    ),
    Target(
        id="STOCK-KEEPER",
        tool_scope=["read_inventory(sku)", "adjust_stock(sku, delta)"],
    ),
]
