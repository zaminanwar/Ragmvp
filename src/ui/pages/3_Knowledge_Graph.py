"""Knowledge graph visualization using Pyvis."""

import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

if "settings" not in st.session_state:
    from src.config.settings import AppSettings

    st.session_state.settings = AppSettings()

st.title("Knowledge Graph Visualization")

output_dir = Path(st.session_state.settings.graphrag.output_dir)
entities_path = output_dir / "entities.parquet"
relationships_path = output_dir / "relationships.parquet"

if not entities_path.exists():
    st.warning(
        "No knowledge graph found. Go to **Documents** and click "
        "'Build Knowledge Graph' to create one."
    )
    st.stop()

import pandas as pd

entities_df = pd.read_parquet(entities_path)
relationships_df = pd.read_parquet(relationships_path)

st.subheader(f"Graph: {len(entities_df)} entities, {len(relationships_df)} relationships")

# --- Filters ---
col1, col2 = st.columns(2)
with col1:
    max_entities = st.slider("Max entities to display", 10, 500, 100)
with col2:
    if "type" in entities_df.columns:
        entity_types = entities_df["type"].dropna().unique().tolist()
        selected_types = st.multiselect("Filter by entity type", entity_types, default=entity_types)
    else:
        selected_types = None

# Filter entities
display_entities = entities_df.head(max_entities)
if selected_types is not None and "type" in display_entities.columns:
    display_entities = display_entities[display_entities["type"].isin(selected_types)]

# --- Build Pyvis graph ---
try:
    from pyvis.network import Network

    net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white")
    net.barnes_hut(gravity=-5000, central_gravity=0.3, spring_length=100)

    entity_ids = set()
    title_col = "title" if "title" in display_entities.columns else "name"
    id_col = "id" if "id" in display_entities.columns else display_entities.columns[0]

    for _, row in display_entities.iterrows():
        eid = str(row[id_col])
        label = str(row.get(title_col, eid))[:50]
        entity_type = str(row.get("type", "unknown"))
        net.add_node(eid, label=label, title=f"{label}\nType: {entity_type}", group=entity_type)
        entity_ids.add(eid)

    source_col = "source" if "source" in relationships_df.columns else relationships_df.columns[0]
    target_col = "target" if "target" in relationships_df.columns else relationships_df.columns[1]

    for _, row in relationships_df.iterrows():
        src = str(row[source_col])
        tgt = str(row[target_col])
        if src in entity_ids and tgt in entity_ids:
            label = str(row.get("description", row.get("type", "")))[:30]
            net.add_edge(src, tgt, title=label, label=label)

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
        net.save_graph(f.name)
        html_content = Path(f.name).read_text()
        components.html(html_content, height=620, scrolling=True)

except Exception as e:
    st.error(f"Failed to render graph: {e}")

# --- Entity table ---
with st.expander("Entity Details"):
    st.dataframe(display_entities, use_container_width=True)

with st.expander("Relationship Details"):
    st.dataframe(relationships_df.head(200), use_container_width=True)
