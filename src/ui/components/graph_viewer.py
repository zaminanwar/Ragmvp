"""Pyvis graph viewer component for Streamlit."""

import tempfile
from pathlib import Path

import streamlit.components.v1 as components
from pyvis.network import Network


def render_graph(entities: list[dict], relationships: list[dict], height: str = "600px"):
    """Render an interactive network graph in Streamlit."""
    net = Network(height=height, width="100%", bgcolor="#222222", font_color="white")
    net.barnes_hut(gravity=-5000, central_gravity=0.3, spring_length=100)

    node_ids = set()
    for entity in entities:
        eid = str(entity.get("id", ""))
        label = str(entity.get("title", entity.get("name", eid)))[:50]
        etype = str(entity.get("type", "unknown"))
        net.add_node(eid, label=label, title=f"{label}\nType: {etype}", group=etype)
        node_ids.add(eid)

    for rel in relationships:
        src = str(rel.get("source", ""))
        tgt = str(rel.get("target", ""))
        if src in node_ids and tgt in node_ids:
            label = str(rel.get("description", rel.get("type", "")))[:30]
            net.add_edge(src, tgt, title=label, label=label)

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
        net.save_graph(f.name)
        html_content = Path(f.name).read_text()
        components.html(html_content, height=int(height.replace("px", "")) + 20, scrolling=True)
