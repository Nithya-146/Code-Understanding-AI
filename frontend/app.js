/**
 * app.js – CodeMind Frontend Logic
 */

document.addEventListener('DOMContentLoaded', () => {
    feather.replace();
    marked.setOptions({
        highlight: function(code, lang) {
            if (lang && hljs.getLanguage(lang)) {
                return hljs.highlight(code, { language: lang }).value;
            }
            return hljs.highlightAuto(code).value;
        }
    });

    // ── Global State ────────────────────────────────────────────────────────
    const state = {
        currentView: 'chat',
        graphData: null,
        d3Simulation: null,
        d3Svg: null,
        d3Zoom: null,
        indexed: false,
    };

    // ── Navigation ──────────────────────────────────────────────────────────
    const views = ['chat', 'graph', 'index'];
    views.forEach(view => {
        document.getElementById(`nav-${view}`).addEventListener('click', (e) => {
            document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
            
            e.currentTarget.classList.add('active');
            document.getElementById(`view-${view}`).classList.add('active');
            state.currentView = view;
            
            if (view === 'graph' && state.graphData) {
                // optional: auto-render graph if data exists but isn't rendered yet
            }
        });
    });

    // ── Status Polling ──────────────────────────────────────────────────────
    async function updateStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            
            const dot = document.querySelector('.status-dot');
            const text = document.getElementById('llm-status-text');
            const detail = document.getElementById('stats-detail');
            
            if (data.llm_available) {
                dot.className = 'status-dot online';
                text.textContent = `${data.llm.provider} online`;
            } else {
                dot.className = 'status-dot offline';
                text.textContent = `${data.llm.provider} offline`;
            }

            if (data.indexed) {
                state.indexed = true;
                detail.textContent = `${data.entity_count} entities · ${data.node_count} nodes`;
                
                // Update Index View stats
                document.getElementById('stats-grid').style.display = 'grid';
                document.getElementById('stat-entities').textContent = data.entity_count;
                document.getElementById('stat-nodes').textContent = data.node_count;
                document.getElementById('stat-edges').textContent = data.edge_count;
                document.getElementById('stat-llm').textContent = data.llm.provider;
                document.getElementById('index-path').value = data.path;
                
                // Update welcome chips
                const chips = document.getElementById('example-queries');
                if (chips.dataset.set !== "true") {
                    chips.innerHTML = `
                        <button class="example-chip query-btn">What are the main classes in this codebase?</button>
                        <button class="example-chip query-btn">Explain the embedding workflow</button>
                    `;
                    chips.dataset.set = "true";
                    document.querySelectorAll('.query-btn').forEach(b => {
                        b.addEventListener('click', () => {
                            document.getElementById('query-input').value = b.textContent;
                            document.getElementById('chat-form').dispatchEvent(new Event('submit'));
                            document.getElementById('query-input').focus();
                        });
                    });
                }
            }
        } catch (e) {
            console.error('Status check failed:', e);
        }
    }
    setInterval(updateStatus, 5000);
    updateStatus();

    // ── Chat Logic ──────────────────────────────────────────────────────────
    const chatForm = document.getElementById('chat-form');
    const queryInput = document.getElementById('query-input');
    const sendBtn = document.getElementById('send-btn');
    const messages = document.getElementById('chat-messages');
    const charCount = document.getElementById('char-count');

    queryInput.addEventListener('input', () => {
        const len = queryInput.value.length;
        charCount.textContent = `${len} / 1000`;
        sendBtn.disabled = len === 0 || len > 1000;
        
        charCount.className = 'char-count';
        if (len > 900) charCount.classList.add('warn');
        if (len > 1000) charCount.classList.add('over');
        
        // Auto-resize
        queryInput.style.height = 'auto';
        queryInput.style.height = Math.min(queryInput.scrollHeight, 180) + 'px';
    });

    queryInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!sendBtn.disabled) chatForm.dispatchEvent(new Event('submit'));
        }
    });

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const q = queryInput.value.trim();
        if (!q) return;

        // Add User Message
        addMessage('user', q);
        queryInput.value = '';
        queryInput.dispatchEvent(new Event('input'));
        
        // Add Typing Indicator
        const typingId = addTypingIndicator();

        try {
            const res = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: q, top_k: 5 })
            });
            const data = await res.json();
            
            document.getElementById(typingId).remove();

            if (res.ok) {
                addMessage('system', data.answer, data.evidence, data.llm_used);
                renderGraph(data.subgraph); // Renders the context subgraph automatically
            } else {
                addMessage('system', `**Error:** ${data.detail}`);
            }
        } catch (err) {
            document.getElementById(typingId).remove();
            addMessage('system', `**Connection Error:** Could not reach the backend.`);
        }
    });

    function addMessage(role, text, evidence = [], llm_used = null) {
        const wrap = document.createElement('div');
        wrap.className = `msg ${role}`;
        
        let header = '';
        if (role === 'system') {
            let badge = '';
            if (llm_used === true) {
                badge = `<span class="answer-badge llm"><i data-feather="cpu" style="width:10px;height:10px;margin-right:3px"></i> LLM Generated</span>`;
            } else if (llm_used === false) {
                badge = `<span class="answer-badge template"><i data-feather="database" style="width:10px;height:10px;margin-right:3px"></i> Graph Data</span>`;
            }
            header = `<div class="msg-label">CodeMind ${badge}</div>`;
        } else {
            header = `<div class="msg-label">You</div>`;
        }

        let html = `
            ${header}
            <div class="msg-bubble">${role === 'user' ? text : marked.parse(text)}</div>
        `;

        // Render Evidence Cards
        if (evidence && evidence.length > 0) {
            let evHtml = `<div class="evidence-section"><div class="evidence-header">Retrieved Context</div><div class="evidence-list">`;
            
            evidence.forEach((ev, idx) => {
                const scorePct = (ev.score * 100).toFixed(1);
                
                // Relationships
                let relHtml = '';
                if (ev.relations && ev.relations.length > 0) {
                    const topRels = ev.relations.slice(0, 4);
                    relHtml = `<div class="ev-relations">`;
                    topRels.forEach(r => {
                        const dir = r.relation.startsWith('<-') ? '←' : '→';
                        const lbl = r.relation.replace('<-', '');
                        relHtml += `<div class="ev-rel-chip">
                            ${dir} <span class="rel-arrow">${lbl}</span> ${r.target.split('::').pop()}
                        </div>`;
                    });
                    relHtml += `</div>`;
                }

                evHtml += `
                    <div class="evidence-card" data-nid="${ev.entity_id}">
                        <div class="evidence-card-header" onclick="this.nextElementSibling.classList.toggle('open'); window.highlightNodeInGraph('${ev.entity_id}')">
                            <div class="ev-badge ${ev.kind}">${ev.kind}</div>
                            <div class="ev-info">
                                <div class="ev-name">${ev.name}</div>
                                <div class="ev-score">Similarity: <span>${scorePct}%</span></div>
                                <div class="ev-file">${ev.file} : L${ev.line_start}-${ev.line_end}</div>
                            </div>
                            <div class="ev-actions">
                                <button class="ev-action-btn" title="View Code" tabindex="-1"><i data-feather="code"></i></button>
                                <button class="ev-action-btn graph-jump-btn" title="Highlight in Graph" tabindex="-1" onclick="event.stopPropagation(); window.focusGraphNode('${ev.entity_id}')"><i data-feather="share-2"></i></button>
                            </div>
                        </div>
                        <div class="ev-snippet">
                            ${relHtml}
                            <pre><code class="language-python">${ev.snippet}</code></pre>
                        </div>
                    </div>
                `;
            });
            evHtml += `</div></div>`;
            html += evHtml;
        }

        wrap.innerHTML = html;
        messages.appendChild(wrap);
        
        // Initialize feather icons and syntax highlighting for new elements
        feather.replace();
        wrap.querySelectorAll('pre code').forEach((block) => {
            hljs.highlightElement(block);
        });
        
        messages.scrollTop = messages.scrollHeight;
    }

    function addTypingIndicator() {
        const id = 'typing-' + Date.now();
        const wrap = document.createElement('div');
        wrap.className = 'msg system';
        wrap.id = id;
        wrap.innerHTML = `
            <div class="msg-label">CodeMind</div>
            <div class="typing-indicator">
                <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
            </div>
        `;
        messages.appendChild(wrap);
        messages.scrollTop = messages.scrollHeight;
        return id;
    }

    // ── Indexing Logic (with SSE) ───────────────────────────────────────────
    const idxBtn = document.getElementById('index-btn');
    const idxResult = document.getElementById('index-result');
    const idxProgressPanel = document.getElementById('index-progress');
    const idxSteps = document.getElementById('sse-steps');
    const fillBar = document.getElementById('progress-fill');
    const fillPct = document.getElementById('progress-pct');
    let sseSource = null;

    idxBtn.addEventListener('click', async () => {
        const path = document.getElementById('index-path').value.trim();
        if (!path) return;

        idxBtn.disabled = true;
        idxBtn.innerHTML = `<i data-feather="loader" class="fa-spin"></i> Indexing...`;
        feather.replace();
        
        idxResult.style.display = 'none';
        idxProgressPanel.style.display = 'block';
        idxSteps.innerHTML = '';
        fillBar.style.width = '0%';
        fillPct.textContent = '0%';

        // Setup SSE listener
        if (sseSource) sseSource.close();
        sseSource = new EventSource('/api/index/stream');
        
        sseSource.onmessage = (event) => {
            if (event.data === ": keepalive") return;
            try {
                const data = JSON.parse(event.data);
                
                // update bar
                if (data.pct !== undefined) {
                    fillBar.style.width = `${data.pct}%`;
                    fillPct.textContent = `${data.pct}%`;
                }
                
                // add step text
                if (data.msg) {
                    // Mark previous step as done
                    const prev = idxSteps.lastElementChild;
                    if (prev) {
                        prev.classList.remove('current');
                        if (!prev.classList.contains('error')) prev.classList.add('done');
                    }
                    
                    const stepEl = document.createElement('div');
                    stepEl.className = `sse-step ${data.error ? 'error' : 'current'}`;
                    stepEl.innerHTML = `<div class="sse-dot"></div> ${data.msg}`;
                    idxSteps.appendChild(stepEl);
                }

                if (data.pct === 100 || data.error) {
                    sseSource.close();
                    idxBtn.disabled = false;
                    idxBtn.innerHTML = `<i data-feather="refresh-cw"></i> <span>Index</span>`;
                    feather.replace();
                    
                    if (!data.error) {
                        idxProgressPanel.style.display = 'none';
                        idxResult.style.display = 'block';
                        idxResult.className = 'index-result success';
                        idxResult.innerHTML = `✅ <b>Indexed</b> ${data.entity_count} entities · ${data.node_count} graph nodes · ${data.edge_count} edges`;
                        updateStatus();
                    }
                }
            } catch (e) {}
        };

        // Kick off the actual indexing POST request
        try {
            const res = await fetch('/api/index', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path })
            });
            if (!res.ok) {
                const err = await res.json();
                idxResult.style.display = 'block';
                idxResult.className = 'index-result error';
                idxResult.innerHTML = `❌ <b>Error:</b> ${err.detail}`;
                if (sseSource) sseSource.close();
                idxProgressPanel.style.display = 'none';
                idxBtn.disabled = false;
                idxBtn.innerHTML = `<i data-feather="refresh-cw"></i> <span>Index</span>`;
                feather.replace();
            }
        } catch (err) {
            idxResult.style.display = 'block';
            idxResult.className = 'index-result error';
            idxResult.innerHTML = `❌ <b>Connection Error</b>`;
            if (sseSource) sseSource.close();
        }
    });

    // ── Graph Rendering (D3.js) ─────────────────────────────────────────────
    
    document.getElementById('btn-full-graph').addEventListener('click', async (e) => {
        const btn = e.currentTarget;
        btn.innerHTML = `<i data-feather="loader" class="fa-spin" style="width:14px;height:14px"></i> Loading...`;
        feather.replace();
        try {
            const res = await fetch('/api/graph');
            const data = await res.json();
            renderGraph(data);
        } catch (err) {
            console.error(err);
        } finally {
            btn.innerHTML = `Full Graph`;
        }
    });

    document.getElementById('btn-reset-zoom').addEventListener('click', () => {
        if (state.d3Svg && state.d3Zoom) {
            state.d3Svg.transition().duration(750)
                .call(state.d3Zoom.transform, d3.zoomIdentity);
        }
    });

    document.getElementById('nd-close').addEventListener('click', () => {
        document.getElementById('node-detail').style.display = 'none';
    });

    function renderGraph(graphData) {
        if (!graphData || !graphData.nodes || graphData.nodes.length === 0) return;
        state.graphData = graphData;

        // Ensure we are on graph view to see it
        document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
        document.getElementById('nav-graph').classList.add('active');
        document.getElementById('view-graph').classList.add('active');
        state.currentView = 'graph';

        const container = document.querySelector('.graph-container');
        const width = container.clientWidth || 800;
        const height = container.clientHeight || 600;
        
        document.getElementById('graph-empty').style.display = 'none';
        const svgEl = document.getElementById('graph-svg');
        svgEl.innerHTML = ''; // clear

        const svg = d3.select('#graph-svg')
            .attr('viewBox', [0, 0, width, height]);

        // Tooltip setup
        const tooltip = d3.select('#graph-tooltip');

        // Extract types for coloring
        const colorScale = {
            'function': '#7c6af7', // accent
            'class':    '#f97316', // orange
            'module':   '#10b981'  // green
        };

        const zoom = d3.zoom()
            .scaleExtent([0.1, 4])
            .on('zoom', (e) => g.attr('transform', e.transform));
        
        svg.call(zoom);
        state.d3Svg = svg;
        state.d3Zoom = zoom;

        const g = svg.append('g').attr('class', 'graph-layer');

        // Edge arrows definition
        svg.append('defs').append('marker')
            .attr('id', 'arrow')
            .attr('viewBox', '0 -5 10 10')
            .attr('refX', 22)
            .attr('refY', 0)
            .attr('markerWidth', 6)
            .attr('markerHeight', 6)
            .attr('orient', 'auto')
            .append('path')
            .attr('fill', 'rgba(124,106,247,0.5)')
            .attr('d', 'M0,-5L10,0L0,5');

        // Simulation setup
        const simulation = d3.forceSimulation(graphData.nodes)
            .force('link', d3.forceLink(graphData.edges).id(d => d.id).distance(100))
            .force('charge', d3.forceManyBody().strength(-300))
            .force('center', d3.forceCenter(width / 2, height / 2))
            .force('collide', d3.forceCollide().radius(30));

        state.d3Simulation = simulation;

        // Edges
        const link = g.append('g')
            .attr('stroke', 'rgba(124,106,247,0.3)')
            .attr('stroke-width', 1.5)
            .selectAll('line')
            .data(graphData.edges)
            .join('line')
            .attr('marker-end', 'url(#arrow)');

        // Edge labels
        const linkLabel = g.append('g')
            .selectAll('text')
            .data(graphData.edges)
            .join('text')
            .attr('font-size', '10px')
            .attr('fill', '#64748b')
            .text(d => d.relation);

        // Nodes
        const node = g.append('g')
            .attr('stroke', 'rgba(0,0,0,0.5)')
            .attr('stroke-width', 2)
            .selectAll('circle')
            .data(graphData.nodes)
            .join('circle')
            .attr('r', 10)
            .attr('fill', d => colorScale[d.kind] || '#94a3b8')
            .attr('id', d => `node-${d.id.replace(/[^a-zA-Z0-9_-]/g, '_')}`) // safe ID for CSS
            .attr('class', 'graph-node')
            .call(drag(simulation))
            .on('mouseover', function(e, d) {
                d3.select(this).attr('stroke', '#fff');
                tooltip.html(`<strong>${d.name}</strong><br><span style="color:#94a3b8">${d.kind}</span>`)
                    .style('left', (e.pageX + 15) + 'px')
                    .style('top', (e.pageY - 15) + 'px')
                    .classed('visible', true);
            })
            .on('mouseout', function(e, d) {
                d3.select(this).attr('stroke', 'rgba(0,0,0,0.5)');
                tooltip.classed('visible', false);
            })
            .on('click', (e, d) => showNodeDetail(d));

        // Node labels
        const labels = g.append('g')
            .selectAll('text')
            .data(graphData.nodes)
            .join('text')
            .attr('dy', 22)
            .attr('text-anchor', 'middle')
            .attr('font-size', '12px')
            .attr('fill', '#e2e8f0')
            .text(d => d.name);

        simulation.on('tick', () => {
            link
                .attr('x1', d => d.source.x)
                .attr('y1', d => d.source.y)
                .attr('x2', d => d.target.x)
                .attr('y2', d => d.target.y);
            
            linkLabel
                .attr('x', d => (d.source.x + d.target.x) / 2)
                .attr('y', d => (d.source.y + d.target.y) / 2 - 4);

            node
                .attr('cx', d => d.x)
                .attr('cy', d => d.y);

            labels
                .attr('x', d => d.x)
                .attr('y', d => d.y);
        });
    }

    function drag(simulation) {
        return d3.drag()
            .on('start', (e, d) => {
                if (!e.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x; d.fy = d.y;
            })
            .on('drag', (e, d) => {
                d.fx = e.x; d.fy = e.y;
            })
            .on('end', (e, d) => {
                if (!e.active) simulation.alphaTarget(0);
                d.fx = null; d.fy = null;
            });
    }

    async function showNodeDetail(nodeData) {
        const panel = document.getElementById('node-detail');
        const nameEl = document.getElementById('nd-name');
        const metaEl = document.getElementById('nd-meta');
        const relEl = document.getElementById('nd-relations');

        panel.style.display = 'block';
        nameEl.textContent = nodeData.name;
        
        metaEl.innerHTML = `
            <div class="nd-meta-row"><span class="nd-meta-label">ID:</span> <span>${nodeData.id}</span></div>
            <div class="nd-meta-row"><span class="nd-meta-label">Kind:</span> <span>${nodeData.kind}</span></div>
            <div class="nd-meta-row"><span class="nd-meta-label">File:</span> <span>${nodeData.file}</span></div>
        `;

        relEl.innerHTML = '<div style="font-size:0.8rem;color:var(--c-text-3)">Loading relations...</div>';

        try {
            const res = await fetch(`/api/subgraph/${encodeURIComponent(nodeData.id)}`);
            if (!res.ok) throw new Error("Failed to load");
            const data = await res.json();
            
            if (data.edges.length === 0) {
                relEl.innerHTML = '<div style="font-size:0.8rem;color:var(--c-text-3)">No relations found.</div>';
                return;
            }

            let html = '<div style="font-size:.8rem;font-weight:600;margin-bottom:8px">1-Hop Relations</div>';
            data.edges.forEach(e => {
                const isOut = (e.source === nodeData.id);
                const other = isOut ? e.target : e.source;
                const otherShort = typeof other === 'string' ? other.split('::').pop() : other;
                const dir = isOut ? '→' : '←';
                
                html += `<div class="rel-item">
                    <span class="rel-arrow">${dir}</span> 
                    <span class="rel-name">[${e.relation}]</span> 
                    <span>${otherShort}</span>
                </div>`;
            });
            relEl.innerHTML = html;
        } catch (e) {
            relEl.innerHTML = '<div style="font-size:0.8rem;color:var(--c-red)">Failed to load relations.</div>';
        }
    }

    // Export graph jump functionality globally for inline onclick handlers in chat HTML
    window.highlightNodeInGraph = function(nodeId) {
        // Just visual highlight, no navigation. Used when expanding an evidence card.
        d3.selectAll('.graph-node').classed('node-highlight', false);
        const safeId = nodeId.replace(/[^a-zA-Z0-9_-]/g, '_');
        d3.select(`#node-${safeId}`).classed('node-highlight', true);
    };

    window.focusGraphNode = function(nodeId) {
        // Navigate to graph view, highlight, zoom to node
        document.getElementById('nav-graph').click();
        
        if (!state.d3Svg || !state.graphData) {
            // Need to fetch graph first
            document.getElementById('btn-full-graph').click();
            setTimeout(() => focusGraphNode(nodeId), 1000); // retry
            return;
        }

        d3.selectAll('.graph-node').classed('node-highlight', false);
        const safeId = nodeId.replace(/[^a-zA-Z0-9_-]/g, '_');
        const nodeEl = d3.select(`#node-${safeId}`);
        
        if (!nodeEl.empty()) {
            nodeEl.classed('node-highlight', true);
            const nData = nodeEl.datum();
            
            // Zoom to it
            const container = document.querySelector('.graph-container');
            const width = container.clientWidth;
            const height = container.clientHeight;
            
            state.d3Svg.transition().duration(750).call(
                state.d3Zoom.transform, 
                d3.zoomIdentity.translate(width/2, height/2).scale(2).translate(-nData.x, -nData.y)
            );
            
            // Open panel
            showNodeDetail(nData);
        }
    };
});
