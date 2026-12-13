// Інтерактивний граф онтології на базі Cytoscape.js
const UNCLASSIFIED = '__none__';
const GRAY = '#94a3b8';

export class OntologyGraph {
  constructor(container, { onSelect } = {}) {
    this.onSelect = onSelect || (() => {});
    this.hiddenClasses = new Set();
    this.opts = { showAssoc: true, showClasses: false, showIsolated: true };
    this.cy = cytoscape({
      container,
      wheelSensitivity: 0.25,
      minZoom: 0.05,
      maxZoom: 4,
      style: [
        { selector: 'node', style: {
          'label': 'data(label)', 'background-color': 'data(color)', 'color': '#0f172a', 'font-size': 11,
          'text-valign': 'bottom', 'text-margin-y': 4, 'width': 'data(size)', 'height': 'data(size)',
          'border-width': 2, 'border-color': '#fff', 'text-wrap': 'ellipsis', 'text-max-width': 140,
          'min-zoomed-font-size': 6, 'text-background-color': '#fff', 'text-background-opacity': 0.7,
          'text-background-padding': 1 } },
        { selector: 'node.unclassified', style: { 'border-style': 'dashed', 'border-color': '#475569' } },
        { selector: 'node.cls', style: { 'shape': 'round-rectangle', 'width': 'label', 'height': 24, 'padding': 6,
          'text-valign': 'center', 'text-margin-y': 0, 'color': '#fff', 'font-weight': 700, 'font-size': 12,
          'text-background-opacity': 0, 'border-width': 0 } },
        { selector: 'edge', style: {
          'width': 1.6, 'line-color': '#64748b', 'target-arrow-color': '#64748b', 'target-arrow-shape': 'triangle',
          'arrow-scale': 0.9, 'curve-style': 'bezier', 'label': 'data(label)', 'font-size': 9, 'color': '#334155',
          'text-rotation': 'autorotate', 'text-background-color': '#f8fafc', 'text-background-opacity': 0.9,
          'text-background-padding': 1, 'min-zoomed-font-size': 7 } },
        { selector: 'edge.assoc', style: { 'line-style': 'dashed', 'line-color': '#cbd5e1', 'target-arrow-shape': 'none',
          'color': '#94a3b8', 'width': 1.2 } },
        { selector: 'edge.type', style: { 'line-style': 'dotted', 'line-color': '#94a3b8', 'target-arrow-shape': 'vee',
          'target-arrow-color': '#94a3b8', 'label': '', 'width': 1 } },
        { selector: 'edge.sub', style: { 'line-color': '#334155', 'target-arrow-shape': 'triangle-backcurve', 'label': 'subClassOf',
          'width': 2 } },
        { selector: ':selected', style: { 'border-color': '#f59e0b', 'border-width': 4, 'line-color': '#f59e0b',
          'target-arrow-color': '#f59e0b', 'z-index': 99 } },
        { selector: '.faded', style: { 'opacity': 0.15 } },
        { selector: '.match', style: { 'border-color': '#ef4444', 'border-width': 4 } },
      ],
    });
    this.cy.on('tap', 'node, edge', (e) => this.onSelect(e.target.data('kind'), e.target.data('ref')));
    this.cy.on('tap', (e) => { if (e.target === this.cy) this.onSelect(null, null); });
  }

  render(ont, layoutName = 'cose') {
    this.ont = ont;
    const classById = Object.fromEntries(ont.classes.map(c => [c.id, c]));
    const degree = {};
    for (const r of ont.relations) { degree[r.subject_id] = (degree[r.subject_id] || 0) + 1; degree[r.object_id] = (degree[r.object_id] || 0) + 1; }
    const els = [];
    for (const i of ont.individuals) {
      const cls = i.class_ids.map(id => classById[id]).filter(Boolean);
      els.push({ group: 'nodes', classes: cls.length ? 'ind' : 'ind unclassified', data: {
        id: 'i:' + i.id, ref: i.id, kind: 'individual', label: i.label,
        color: cls.length ? cls[0].color : GRAY, classKeys: cls.length ? cls.map(c => c.id) : [UNCLASSIFIED],
        size: Math.min(46, 18 + 4 * Math.sqrt((degree[i.id] || 0) + (i.mention_count || 0))) } });
    }
    for (const r of ont.relations) {
      els.push({ group: 'edges', classes: r.kind === 'associative' ? 'rel assoc' : 'rel', data: {
        id: 'r:' + r.id, ref: r.id, kind: 'relation', source: 'i:' + r.subject_id, target: 'i:' + r.object_id,
        label: r.predicate, assoc: r.kind === 'associative' } });
    }
    for (const c of ont.classes) {
      els.push({ group: 'nodes', classes: 'cls', data: { id: 'c:' + c.id, ref: c.id, kind: 'class', label: c.label,
        color: c.color, size: 24, classKeys: [c.id] } });
      if (c.parent_id) els.push({ group: 'edges', classes: 'sub', data: { id: 's:' + c.id, source: 'c:' + c.id, target: 'c:' + c.parent_id, kind: 'class', ref: c.id } });
    }
    for (const i of ont.individuals) {
      for (const cid of i.class_ids) els.push({ group: 'edges', classes: 'type', data: { id: `t:${i.id}:${cid}`, source: 'i:' + i.id, target: 'c:' + cid, kind: 'class', ref: cid } });
    }
    this.cy.batch(() => { this.cy.elements().remove(); this.cy.add(els); });
    this.applyFilters();
    if (layoutName) this.layout(layoutName);
  }

  setClassVisible(classKey, visible) { if (visible) this.hiddenClasses.delete(classKey); else this.hiddenClasses.add(classKey); this.applyFilters(); }
  setOption(name, value) { this.opts[name] = value; this.applyFilters(); }

  applyFilters() {
    const cy = this.cy;
    cy.batch(() => {
      cy.nodes('.ind').forEach(n => {
        const keys = n.data('classKeys');
        n.style('display', keys.every(k => this.hiddenClasses.has(k)) ? 'none' : 'element');
      });
      cy.nodes('.cls').forEach(n => n.style('display', this.opts.showClasses && !this.hiddenClasses.has(n.data('ref')) ? 'element' : 'none'));
      cy.edges('.assoc').style('display', this.opts.showAssoc ? 'element' : 'none');
      cy.edges('.type, .sub').style('display', this.opts.showClasses ? 'element' : 'none');
      cy.edges().forEach(e => { if (e.source().style('display') === 'none' || e.target().style('display') === 'none') e.style('display', 'none'); });
      if (!this.opts.showIsolated) {
        cy.nodes('.ind').forEach(n => {
          if (n.style('display') === 'none') return;
          const visibleEdges = n.connectedEdges().filter(e => e.style('display') !== 'none');
          if (!visibleEdges.length) n.style('display', 'none');
        });
      }
    });
  }

  layout(name = 'cose') {
    const visible = this.cy.elements().filter(e => e.style('display') !== 'none');
    const n = visible.nodes().length;
    const opts = { name, animate: n < 150, animationDuration: 400, fit: true, padding: 30 };
    if (name === 'cose') Object.assign(opts, { nodeRepulsion: () => 9000, idealEdgeLength: () => 90, numIter: n > 200 ? 600 : 1200,
      componentSpacing: 60, nodeOverlap: 12 });
    if (name === 'breadthfirst') Object.assign(opts, { directed: true, spacingFactor: 1.1 });
    if (name === 'concentric') Object.assign(opts, { concentric: (nd) => nd.degree(), levelWidth: () => 2, minNodeSpacing: 20 });
    visible.layout(opts).run();
  }

  zoom(f) { this.cy.zoom({ level: this.cy.zoom() * f, renderedPosition: { x: this.cy.width() / 2, y: this.cy.height() / 2 } }); }
  fit() { this.cy.fit(this.cy.elements().filter(e => e.style('display') !== 'none'), 30); }

  select(kind, id) {
    this.cy.elements().unselect();
    if (!kind) return;
    const el = this.cy.getElementById((kind === 'individual' ? 'i:' : kind === 'relation' ? 'r:' : 'c:') + id);
    if (el && el.length) {
      el.select();
      if (el.style('display') !== 'none') this.cy.animate({ center: { eles: el }, duration: 250 });
    }
  }

  search(text) {
    const q = (text || '').trim().toLowerCase();
    this.cy.elements().removeClass('faded match');
    if (!q) return 0;
    const hits = this.cy.nodes('.ind').filter(n => n.data('label').toLowerCase().includes(q));
    this.cy.elements().addClass('faded');
    hits.removeClass('faded').addClass('match');
    hits.connectedEdges().removeClass('faded');
    if (hits.length) this.cy.animate({ fit: { eles: hits, padding: 80 }, duration: 300 });
    return hits.length;
  }

  destroy() { this.cy.destroy(); }
}

export { UNCLASSIFIED };
