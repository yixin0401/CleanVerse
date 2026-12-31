import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Background, BackgroundVariant, Handle, MarkerType, Position, ReactFlow,
  ReactFlowProvider, useEdgesState, useNodesInitialized, useNodesState, useReactFlow, useViewport } from '@xyflow/react';
import type { Edge, Node, NodeProps } from '@xyflow/react';
import dagre from '@dagrejs/dagre';
import { classifyMessage, formatJson, mergeMessages, mergeSnapshots, pythonCall, sessionForNode, toolResultFields } from './model';
import type { DagNode, Message, MessageData, Run, RunData, Session, Snapshot, Status } from './model';
import '@xyflow/react/dist/style.css';
import './style.css';
import './markdown.css';

type IconName = 'graph' | 'search' | 'chevron' | 'left' | 'right' | 'first' | 'play' | 'pause' |
  'live' | 'check' | 'clock' | 'download' | 'more' | 'panel' | 'bot' | 'terminal' | 'minus' | 'plus' |
  'fit' | 'book' | 'refresh' | 'close' | 'filter' | 'arrow' | 'file' | 'error' | 'user' | 'clipboard';
function Icon({ name, size = 18, ...rest }: { name: IconName; size?: number; className?: string }) {
  const paths: Record<IconName, React.ReactNode> = {
    graph: <><rect x="3" y="3" width="7" height="7" rx="1.6"/><rect x="14" y="14" width="7" height="7" rx="1.6"/><path d="M6.5 10v6a2 2 0 0 0 2 2H14M10 6.5h6a2 2 0 0 1 2 2V14"/></>,
    search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></>,
    chevron: <path d="m7 9 5 5 5-5"/>, left: <path d="m14 6-6 6 6 6"/>,
    right: <path d="m10 6 6 6-6 6"/>, first: <><path d="M5 5v14m13-13L8 12l10 6Z"/></>,
    play: <path d="m8 4 12 8-12 8Z"/>, pause: <><path d="M8 5v14M16 5v14"/></>,
    live: <><path d="M5 6a9 9 0 0 0 0 12M19 6a9 9 0 0 1 0 12M8 9a5 5 0 0 0 0 6M16 9a5 5 0 0 1 0 6"/><circle cx="12" cy="12" r="1.5"/></>,
    check: <><circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/></>,
    clock: <><path d="M4 4v5h5M4 9a8 8 0 1 1-1 5M12 7v5l3 2"/></>,
    download: <><path d="M12 3v12m-4-4 4 4 4-4M4 16v5h16v-5"/></>,
    more: <><circle cx="5" cy="12" r=".7"/><circle cx="12" cy="12" r=".7"/><circle cx="19" cy="12" r=".7"/></>,
    panel: <><rect x="3" y="4" width="18" height="16" rx="1"/><path d="M9 4v16m6-12-3 4 3 4"/></>,
    bot: <><rect x="4" y="7" width="16" height="13" rx="3"/><path d="M12 3v4M2 12h2m16 0h2M8 12v3m8-3v3m-7 2h6"/></>,
    terminal: <><path d="m4 5 6 6-6 6m9 1h7"/></>, minus: <path d="M5 12h14"/>,
    plus: <path d="M5 12h14M12 5v14"/>, fit: <path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/>,
    book: <><path d="M12 5c-3-2-6-2-9-1v15c3-1 6-1 9 1 3-2 6-2 9-1V4c-3-1-6-1-9 1Zm0 0v15"/></>,
    refresh: <><path d="M20 8a8 8 0 1 0 0 8m0-13v5h-5"/></>,
    close: <path d="m6 6 12 12M18 6 6 18"/>, filter: <path d="M3 5h18M6 11h12m-9 6h6"/>,
    arrow: <path d="M20 12H4m5-5-5 5 5 5"/>, file: <><path d="M5 3h9l5 5v13H5Zm9 0v6h5M8 13h8m-8 4h6"/></>,
    error: <><circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m0-6-6 6"/></>,
    user: <><circle cx="12" cy="8" r="4"/><path d="M4 21v-2a8 8 0 0 1 16 0v2"/></>,
    clipboard: <><rect x="7" y="3" width="10" height="4" rx="1"/><path d="M7 5H5v16h14V5h-2M8 12l2 2 4-4M8 17h8"/></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...rest}>{paths[name]}</svg>;
}
const statusLabel: Record<Status, string> = { pending: 'Pending', completed: 'Completed', failed: 'Failed' };
function Badge({ status }: { status: Status }) {
  return <span className={`badge ${status}`}><i/>{statusLabel[status]}</span>;
}
function IconButton({ icon, label, onClick, disabled = false, className = '' }: {
  icon: IconName; label: string; onClick: () => void; disabled?: boolean; className?: string;
}) {
  return <button type="button" className={`icon-button ${className}`} title={label} aria-label={label}
    disabled={disabled} onClick={onClick}><Icon name={icon}/></button>;
}
function Empty({ icon = 'graph', title, text }: { icon?: IconName; title: string; text: string }) {
  return <div className="empty"><span className="empty-icon"><Icon name={icon} size={28}/></span>
    <strong>{title}</strong><p>{text}</p></div>;
}
const time = (value: number) => value ? new Date(value * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : 'No logs yet';
const date = (value: number) => value ? new Date(value * 1000).toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' }) : 'NEW EXECUTION';
async function getJSON<T,>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, cache: 'no-store' });
  if (!response.ok) throw new Error(`Preview could not read logs (HTTP ${response.status}). Retrying…`);
  return response.json();
}

type TaskFlowNode = Node<{ task: DagNode; ordinal: number }, 'task'>;
function TaskNode({ data, selected }: NodeProps<TaskFlowNode>) {
  const { task, ordinal } = data;
  return <div className={`task-node ${task.status} ${selected ? 'is-selected' : ''}`}>
    <Handle type="target" position={Position.Top}/>
    <div className="node-eyebrow"><span>{String(ordinal).padStart(2, '0')} / {task.node_id}</span>
      {task.status === 'pending' ? <span className="pending-ring"/> : <Icon name={task.status === 'completed' ? 'check' : 'error'} size={16}/>}</div>
    <div className="node-operation">{task.operation}</div>
    <div className="node-title" title={task.instruction}>{task.instruction || task.operation}</div>
    <div className="node-bottom"><span>{task.status === 'pending' ? 'Waiting for dependencies' : statusLabel[task.status]}</span></div>
    <Handle type="source" position={Position.Bottom}/>
  </div>;
}
const nodeTypes = { task: TaskNode };
function GraphControls() {
  const { zoomIn, zoomOut, fitView } = useReactFlow();
  const { zoom } = useViewport();
  return <div className="graph-controls"><IconButton icon="minus" label="Zoom out" onClick={() => void zoomOut()}/>
    <span>{Math.round(zoom * 100)}%</span><IconButton icon="plus" label="Zoom in" onClick={() => void zoomIn()}/>
    <IconButton icon="fit" label="Fit graph" onClick={() => void fitView({ padding: .18, duration: 250 })}/></div>;
}
function Graph({ snapshot, selected, onSelect }: { snapshot?: Snapshot; selected: string | null; onSelect: (node: DagNode) => void }) {
  const tasks = snapshot?.nodes ?? [];
  // Relayout only when topology changes. Selecting a snapshot preserves node positions and viewport.
  const topology = JSON.stringify(tasks.map(node => [node.node_id, node.BlockBy]));
  const positions = useMemo(() => {
    const graph = new dagre.graphlib.Graph().setGraph({ rankdir: 'TB', nodesep: 95, ranksep: 64, marginx: 20, marginy: 20 });
    graph.setDefaultEdgeLabel(() => ({}));
    const entries = JSON.parse(topology) as [string, string[]][];
    const ids = new Set(entries.map(([id]) => id));
    entries.forEach(([id]) => graph.setNode(id, { width: 260, height: 112 }));
    entries.forEach(([id, dependencies]) => dependencies.forEach(source => { if (ids.has(source)) graph.setEdge(source, id); }));
    dagre.layout(graph);
    return new Map(entries.map(([id]) => [id, { x: graph.node(id).x - 130, y: graph.node(id).y - 56 }]));
  }, [topology]);
  const [nodes, setNodes, onNodesChange] = useNodesState<TaskFlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const { fitView } = useReactFlow();
  const nodesInitialized = useNodesInitialized();
  const centered = useRef(false);
  useEffect(() => {
    setNodes(previous => tasks.map((task, index) => ({ id: task.node_id, type: 'task',
      data: { task, ordinal: index + 1 }, selected: selected === task.node_id,
      position: previous.find(node => node.id === task.node_id)?.position ?? positions.get(task.node_id)!,
    })));
    const ids = new Map(tasks.map(node => [node.node_id, node]));
    setEdges(tasks.flatMap(task => task.BlockBy.filter(source => ids.has(source)).map(source => {
      const highlighted = task.node_id === selected || source === selected;
      const complete = ids.get(source)?.status === 'completed';
      const color = highlighted ? '#6266f1' : complete ? '#8fbeb1' : '#bdc8d8';
      return { id: `${source}->${task.node_id}`, source, target: task.node_id, type: 'smoothstep',
        style: { stroke: color, strokeWidth: highlighted ? 2 : 1.6, strokeDasharray: complete ? undefined : '4 5' },
        markerEnd: { type: MarkerType.ArrowClosed, color, width: 12, height: 12 } };
    })));
  }, [snapshot, selected, positions, setNodes, setEdges]);
  useEffect(() => {
    if (!nodesInitialized || centered.current) return;
    centered.current = true;
    void fitView({ minZoom: 1, maxZoom: 1 });
  }, [nodesInitialized, fitView]);
  const done = tasks.filter(node => node.status === 'completed').length;
  return <div className="graph-canvas">
    <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange} onNodeClick={(_, node) => onSelect(node.data.task)}
      nodesConnectable={false} edgesReconnectable={false} deleteKeyCode={null}
      minZoom={.15} maxZoom={1.75} defaultViewport={{ x: 0, y: 0, zoom: 1 }}
      proOptions={{ hideAttribution: true }} aria-label="Task dependency graph">
      <Background variant={BackgroundVariant.Dots} gap={24} size={1} color="#dce1eb"/>
      <GraphControls/>
    </ReactFlow>
    {!tasks.length && <div className="graph-empty"><Empty title="Waiting for the first plan"
      text="The graph appears when the scheduler saves a DAG snapshot. Agent conversations are already available on the right."/></div>}
    {tasks.length > 0 && <div className="snapshot-summary"><span>AT THIS SNAPSHOT</span>
      <div className="summary-bars">{tasks.map(node => <i key={node.node_id} className={node.status}/>)}</div>
      <small>{done} done · {tasks.filter(n => n.status === 'failed').length} failed · {tasks.filter(n => n.status === 'pending').length} pending</small></div>}
  </div>;
}

function Timeline({ snapshots, position, onMove, playing, setPlaying }: {
  snapshots: Snapshot[]; position: number | null; onMove: (position: number | null) => void;
  playing: boolean; setPlaying: (playing: boolean) => void;
}) {
  const current = Math.min(position ?? snapshots.length - 1, snapshots.length - 1);
  const snapshot = snapshots[current];
  const behind = Math.max(0, snapshots.length - 1 - current);
  const total = snapshot?.nodes.length ?? 0;
  const completed = snapshot?.nodes.filter(node => node.status === 'completed').length ?? 0;
  const percentage = total ? Math.round(completed / total * 100) : 0;
  const move = (value: number) => { setPlaying(false); onMove(Math.max(0, Math.min(value, snapshots.length - 1))); };
  return <section className="timeline" aria-label="Snapshot timeline">
    <div className="timeline-heading"><div><strong>Snapshot timeline</strong><span className="mono">{snapshot?.index ?? 0} / {snapshots.at(-1)?.index ?? 0}</span></div>
      <div><span className="behind-label">{behind ? `${behind} snapshots behind live` : 'Following latest snapshot'}</span>
        <button className="button" onClick={() => { onMove(null); setPlaying(false); }}><Icon name="live" size={16}/>Jump to live</button></div></div>
    <div className="slider-wrap">
      <div className="slider-ticks" aria-hidden="true">{snapshots.length <= 150 && snapshots.map(s => <i key={s.index}/>)}</div>
      <input type="range" aria-label="DAG snapshot" min={0} max={Math.max(0, snapshots.length - 1)} step={1}
        value={Math.max(0, current)} disabled={snapshots.length < 2} onChange={event => move(Number(event.target.value))}
        style={{ '--progress': `${snapshots.length > 1 ? current / (snapshots.length - 1) * 100 : 0}%` } as React.CSSProperties}/>
      <div className="slider-labels mono"><span>Snapshot {snapshots[0]?.index ?? '—'}</span>
        <span className="current-snapshot">{snapshot ? `Snapshot ${snapshot.index}` : 'No snapshots yet'}</span>
        <span>{snapshots.at(-1)?.index ?? 0} LIVE</span></div>
    </div>
    <div className="timeline-bottom"><div className="playback-controls">
      <IconButton icon="first" label="First snapshot" disabled={!snapshots.length || current === 0} onClick={() => move(0)}/>
      <IconButton icon="left" label="Previous snapshot" disabled={!snapshots.length || current === 0} onClick={() => move(current - 1)}/>
      <IconButton icon={playing ? 'pause' : 'play'} className="primary" label={playing ? 'Pause replay' : 'Play snapshots'}
        disabled={!snapshots.length} onClick={() => setPlaying(!playing)}/>
      <IconButton icon="right" label="Next snapshot" disabled={!behind} onClick={() => move(current + 1)}/>
    </div><div className="completion"><Icon name="check" size={16}/><span>{completed} of {total} nodes completed</span><small>{percentage}%</small></div></div>
  </section>;
}

function TextBody({ text }: { text: string }) {
  const body = <div className="message-text markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown></div>;
  if (text.length > 1500) return <details className="long-message"><summary>Read full message</summary>{body}</details>;
  return body;
}
function MessageCard({ message, agent, text, takeaway = false, systemTitle }: {
  message: Message; agent: string; text: string; takeaway?: boolean; systemTitle?: string;
}) {
  const user = message.role === 'user';
  return <details className={`tool-card message-card ${systemTitle ? `system${user ? ' reminder' : ''}` : user ? 'user' : 'assistant'} ${takeaway ? 'takeaway' : ''}`}>
    <summary><Icon name="chevron" size={14}/><Icon name={systemTitle ? 'file' : user ? 'user' : 'bot'} size={16}/>
      <strong>{systemTitle ?? (user ? 'User' : takeaway ? 'Final takeaway' : 'Agent')}</strong>
      {!systemTitle && <small className="mono">{user ? 'request / context' : agent}</small>}<span className="mono">#{message.index}</span></summary>
    <pre><code className="language-text">{text}</code></pre>
  </details>;
}
function ToolBody({ kind, title, body }: { kind: 'call' | 'result'; title: string; body: string }) {
  if (kind === 'result') return <div className="tool-output">{toolResultFields(body).map(field =>
    <section className="tool-section" key={field.name}>{field.name && <h4 className="mono">{field.name}</h4>}
      <pre>{field.text === '' ? '(empty)' : field.text}</pre></section>)}</div>;
  const python = title === 'python' ? pythonCall(body) : null;
  if (python) return <div className="tool-output"><section className="tool-section"><h4 className="mono">Python</h4>
    <div className="markdown-body"><pre><code className="language-python">{python.code}</code></pre></div></section>
    {python.extra && <section className="tool-section"><h4 className="mono">Other arguments</h4><pre>{python.extra}</pre></section>}</div>;
  return <pre>{formatJson(body)}</pre>;
}
function ChatMessage({ message, agent }: { message: Message; agent: string }) {
  const parsed = classifyMessage(message.content, message.role);
  const reminder = message.role === 'user' && /^\s*<system_reminder>[\s\S]*<\/system_reminder>\s*$/.test(message.content);
  if (message.role === 'system' || reminder) return <MessageCard message={message} agent={agent}
    text={message.content} systemTitle={reminder ? 'System reminder' : 'System instructions'}/>;
  if (parsed.kind === 'call' || parsed.kind === 'result') return <>
    {parsed.text && <MessageCard message={message} agent={agent} text={parsed.text}/>}
    <details className={`tool-card ${parsed.kind}`}>
      <summary><Icon name="chevron" size={14}/><Icon name="terminal" size={16}/><strong className="mono">{parsed.title}</strong>
        <span className="mono">#{message.index}</span></summary><ToolBody kind={parsed.kind} title={parsed.title} body={parsed.body}/></details>
  </>;
  return <>
    {parsed.text && <MessageCard message={message} agent={agent} text={parsed.text}/>}
    <MessageCard message={message} agent={agent} text={parsed.body} takeaway={parsed.kind === 'takeaway'}/>
  </>;
}

function DetailPanel({ runId, sessions, node, sessionId, onSession, snapshotIndex, modelName, onCollapse }: {
  runId: string; sessions: Session[]; node?: DagNode; sessionId: string;
  onSession: (session: string) => void; snapshotIndex?: number; modelName?: string; onCollapse: () => void;
}) {
  const [tab, setTab] = useState('chat');
  const [messages, setMessages] = useState<Message[]>([]);
  const [error, setError] = useState('');
  const [warnings, setWarnings] = useState<string[]>([]);
  const [autoScroll, setAutoScroll] = useState(true);
  const scroll = useRef<HTMLDivElement>(null);
  const session = sessions.find(s => s.id === sessionId);
  const [stage, name] = sessionId.split('/');
  useEffect(() => {
    setMessages([]); setError(''); setWarnings([]);
    const controller = new AbortController();
    let timer: number;
    let cursor = 0, revision = '';
    const poll = async () => {
      try {
        if (runId && stage && name) {
          const payload = await getJSON<MessageData>(`/api/runs/${encodeURIComponent(runId)}/sessions/${encodeURIComponent(stage)}/${encodeURIComponent(name)}?after=${cursor}&revision=${revision}`, controller.signal);
          if (controller.signal.aborted) return;
          cursor = payload.cursor; revision = payload.revision;
          setMessages(previous => mergeMessages(previous, payload));
          setWarnings(payload.warnings); setError('');
        }
      } catch (error) { if (!controller.signal.aborted) setError((error as Error).message); }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 1000);
    };
    void poll();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [runId, stage, name]);
  useEffect(() => {
    if (autoScroll && tab === 'chat' && scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [messages, autoScroll, tab]);
  const toolCount = messages.filter(m => classifyMessage(m.content, m.role).kind === 'call').length;
  const source = session?.source ?? (stage && name ? `logs/${stage}/${name}.jsonl` : '');
  const options = [...sessions];
  if (sessionId && !session) options.push({ id: sessionId, name, stage, count: 0, updated_at: 0, source });
  return <aside className="detail-panel">
    <div className="detail-header"><div className="detail-eyebrow mono">{node ? `${node.node_id} / ${stage || 'execute'}` : 'WORKFLOW / AGENT SESSION'}
      <IconButton icon="panel" label="Collapse details" onClick={onCollapse}/></div>
      <div className="detail-title"><h2 title={node?.instruction}>{node ? node.instruction || node.operation : name ? name[0].toUpperCase() + name.slice(1) : 'Agent conversations'}</h2>
        {node && <Badge status={node.status}/>}</div>
      <div className="detail-subtitle mono">{node?.operation ?? 'Decomposition, planning and execution'}
        {modelName && <span>Model {modelName}</span>}</div>
      <label className="session-select"><span>Session</span><select aria-label="Agent conversation" value={sessionId} onChange={event => onSession(event.target.value)}>
        {!options.length && <option value="">Waiting for Agent logs</option>}
        {options.map(s => <option value={s.id} key={s.id}>{s.stage} / {s.name} · {s.count} messages</option>)}
      </select><Icon name="chevron" size={14}/></label>
    </div>
    <div className="detail-tabs"><button className={tab === 'chat' ? 'active' : ''} onClick={() => setTab('chat')}>Chat history <span>{messages.length}</span></button>
      <button className={tab === 'artifacts' ? 'active' : ''} onClick={() => setTab('artifacts')}>Artifacts</button>
      <button className={tab === 'metadata' ? 'active' : ''} onClick={() => setTab('metadata')}>Metadata</button></div>
    {tab === 'chat' ? <><div className="chat-toolbar"><span>Live conversation</span><label><input type="checkbox" checked={autoScroll} onChange={event => setAutoScroll(event.target.checked)}/>Follow latest</label></div>
      <div className="chat-scroll" ref={scroll} onScroll={event => {
        const pane = event.currentTarget;
        if (pane.scrollHeight - pane.clientHeight - pane.scrollTop > 32) setAutoScroll(false);
      }}>
        {node && <div className="handoff"><div><Icon name="clipboard" size={15}/>TASK INSTRUCTION</div><TextBody text={node.instruction}/></div>}
        {error && <div className="inline-error" role="status">{error}</div>}
        {warnings.length > 0 && <div className="inline-error">{warnings.join('\n')}</div>}
        {messages.map(message => <ChatMessage key={message.index} message={message} agent={stage ?? 'agent'}/>)}
        {!messages.length && <Empty icon="bot" title="No messages yet" text="New complete messages appear here automatically as the Agent log grows."/>}
        {messages.length > 0 && <div className="stream-end">Latest complete message · updates automatically</div>}
      </div><footer className="chat-footer"><span><Icon name="file" size={15}/>{messages.length} messages</span><span className="mono">{toolCount} tool calls · read-only</span></footer></>
      : tab === 'metadata' ? <div className="metadata-scroll"><h3>Node metadata</h3>
        {node ? <dl>{Object.entries(node).map(([key, value]) => <React.Fragment key={key}><dt>{key}</dt><dd>{Array.isArray(value) ? value.join(', ') || 'None' : String(value)}</dd></React.Fragment>)}</dl> : <p>Select a graph node to inspect its fields.</p>}
        <h3>Log source</h3><code>{runId}/{source}</code><p>Snapshot {snapshotIndex ?? '—'} controls the graph. Conversations always show the latest saved messages.</p>
        <p>Message timestamps, model names and token usage are not present in these logs.</p></div>
      : <Empty icon="file" title="Artifacts are outside this preview" text="This viewer reads DAG snapshots and Agent conversations only. Artifact and worktree files are not accessed."/>}
  </aside>;
}

function App() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState('');
  const [run, setRun] = useState<RunData>();
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [position, setPosition] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [selection, setSelection] = useState<{ node?: DagNode; sessionId: string }>({ sessionId: '' });
  const [search, setSearch] = useState('');
  const [error, setError] = useState('');
  const [runError, setRunError] = useState('');
  const [sidebar, setSidebar] = useState(true);
  const [details, setDetails] = useState(true);
  const [help, setHelp] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const initialized = useRef(false);
  const runIdRef = useRef(runId); runIdRef.current = runId;
  useEffect(() => {
    const controller = new AbortController(); let timer: number;
    const poll = async () => {
      try {
        const payload = await getJSON<{ runs: Run[]; default_run: string | null }>('/api/runs', controller.signal);
        if (controller.signal.aborted) return;
        setRuns(payload.runs); setError('');
        if (!runIdRef.current && payload.runs.length) setRunId(payload.default_run ?? payload.runs[0].id);
      } catch (error) { if (!controller.signal.aborted) setError((error as Error).message); }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 1000);
    }; void poll();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [refresh]);
  useEffect(() => {
    setRun(undefined); setSnapshots([]); setPosition(null); setPlaying(false); setRunError('');
    setSelection({ sessionId: '' }); initialized.current = false;
    if (!runId) return;
    const controller = new AbortController(); let timer: number; let cursor = 0, revision = '';
    const poll = async () => {
      try {
        const payload = await getJSON<RunData>(`/api/runs/${encodeURIComponent(runId)}?after=${cursor}&revision=${revision}`, controller.signal);
        if (controller.signal.aborted) return;
        cursor = payload.cursor; revision = payload.revision;
        setRun(payload); setRunError('');
        setSnapshots(previous => mergeSnapshots(previous, payload));
        if (!initialized.current) {
          const latest = payload.snapshots.at(-1)?.nodes;
          if (latest?.length) {
            const candidate = latest.find(n => n.status === 'pending' && payload.sessions.some(s => s.name === n.node_id)) ?? latest[0];
            setSelection({ node: candidate, sessionId: sessionForNode(candidate.node_id, payload.sessions) });
            initialized.current = true;
          } else if (payload.sessions.length) {
            setSelection({ sessionId: payload.sessions.find(s => s.stage === 'plan')?.id ?? payload.sessions[0].id });
          }
        }
      } catch (error) { if (!controller.signal.aborted) setRunError((error as Error).message); }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 1000);
    }; void poll();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [runId, refresh]);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setPosition(previous => {
      if (previous === null || previous >= snapshots.length - 1) return null;
      return previous + 1;
    }), 900);
    return () => window.clearInterval(timer);
  }, [playing, snapshots.length]);
  useEffect(() => {
    if (position !== null && position >= snapshots.length && snapshots.length) setPosition(snapshots.length - 1);
  }, [position, snapshots.length]);
  const snapshot = snapshots[Math.min(position ?? snapshots.length - 1, snapshots.length - 1)];
  const latestNodes = snapshots.at(-1)?.nodes ?? [];
  const node = selection.node ? snapshot?.nodes.find(n => n.node_id === selection.node!.node_id)
    ?? latestNodes.find(n => n.node_id === selection.node!.node_id) ?? selection.node : undefined;
  const selectNode = useCallback((node: DagNode) => {
    initialized.current = true; setSelection({ node, sessionId: sessionForNode(node.node_id, run?.sessions ?? []) }); setDetails(true);
  }, [run?.sessions]);
  const selectSession = (id: string) => {
    initialized.current = true;
    const session = run?.sessions.find(s => s.id === id);
    const related = session && ['execute', 'merge'].includes(session.stage)
      ? snapshot?.nodes.find(n => n.node_id === session.name) ?? latestNodes.find(n => n.node_id === session.name) : undefined;
    setSelection({ node: related, sessionId: id });
  };
  const visibleRuns = runs.filter(item => `${item.id} ${item.title}`.toLowerCase().includes(search.toLowerCase()));
  return <div className={`app ${sidebar ? '' : 'sidebar-collapsed'} ${details ? '' : 'details-collapsed'}`}>
    <header className="topbar"><div className="brand"><span className="brand-icon"><Icon name="graph" size={22}/></span>CleanVerse Dashboard</div>
      <div className="top-actions"><span className={`connection ${error || runError ? 'offline' : ''}`}><Icon name="live" size={17}/>{error || runError ? 'Reconnecting to logs' : 'Local preview connected'}</span>
        <IconButton icon="book" label="Preview help" onClick={() => setHelp(true)}/>
        <IconButton icon="refresh" label="Refresh preview" onClick={() => setRefresh(value => value + 1)}/><span className="avatar">CM</span></div></header>
    {sidebar ? <aside className="sidebar"><div className="sidebar-heading"><h2>Executions <span>{runs.length}</span></h2>
      <IconButton icon="panel" label="Collapse executions" onClick={() => setSidebar(false)}/></div>
      <label className="search"><Icon name="search" size={17}/><input placeholder="Search executions" value={search} onChange={event => setSearch(event.target.value)} aria-label="Search executions"/></label>
      <nav className="execution-list" aria-label="Executions">{visibleRuns.map((item, index) => <React.Fragment key={item.id}>
        {(index === 0 || date(visibleRuns[index - 1].updated_at) !== date(item.updated_at)) && <div className="date-heading">{date(item.updated_at)}</div>}
        <button className={`execution ${runId === item.id ? 'selected' : ''}`} onClick={() => setRunId(item.id)}>
          <div className="execution-meta"><span className="mono execution-id" title={item.id}>{item.id}</span><span>{time(item.updated_at)}</span></div>
          <strong title={item.title}>{item.title}</strong><div className="execution-bottom"><Badge status={item.status}/>
            <span className="mono">{item.counts.completed}/{Object.values(item.counts).reduce((a, b) => a + b, 0)} done</span></div></button>
      </React.Fragment>)}{!visibleRuns.length && <p className="no-executions">{runs.length ? 'No matching executions.' : 'Waiting for saved runs…'}</p>}</nav>
    </aside> : <button className="expand-sidebar" title="Show executions" aria-label="Show executions" onClick={() => setSidebar(true)}><Icon name="panel"/></button>}
    <main className="workspace"><section className="run-header"><div className="run-header-top"><div><span className="mono execution-id" title={runId}>{runId || 'NO EXECUTION'}</span>{run && <Badge status={run.status}/>}</div>
      {!details && <IconButton icon="panel" label="Show details" onClick={() => setDetails(true)}/>}</div>
      <div className="run-title"><h1 title={run?.title}>{run?.title ?? 'Your workflow, in view'}</h1></div></section>
      <div className="graph-heading"><div><Icon name="graph" size={18}/><strong>Task graph</strong><span>{snapshot?.nodes.length ?? 0} nodes</span></div>
        <div className="legend"><span><i className="completed"/>Completed</span><span><i className="failed"/>Failed</span><span><i className="pending"/>Pending</span></div></div>
      {(error || runError) && <div className="inline-error" role="status">{error || runError}</div>}
      {!!run?.warnings.length && <details className="read-warnings"><summary>{run.warnings.length} log warning(s)</summary>{run.warnings.map((warning, i) => <div key={i}>{warning}</div>)}</details>}
      <ReactFlowProvider key={runId}><Graph snapshot={snapshot} selected={node?.node_id ?? null} onSelect={selectNode}/></ReactFlowProvider>
      <Timeline snapshots={snapshots} position={position} onMove={setPosition} playing={playing} setPlaying={setPlaying}/>
    </main>
    {details && <DetailPanel runId={runId} sessions={run?.sessions ?? []} node={node} sessionId={selection.sessionId} onSession={selectSession}
      snapshotIndex={snapshot?.index} modelName={run?.model_name} onCollapse={() => setDetails(false)}/>}
    {help && <div className="modal-backdrop" onClick={() => setHelp(false)}><section role="dialog" aria-modal="true" aria-label="About this preview" className="help-dialog" onClick={event => event.stopPropagation()}>
      <IconButton icon="close" label="Close help" onClick={() => setHelp(false)}/><span className="brand-icon"><Icon name="graph" size={24}/></span><h2>A window into your workflow</h2>
      <p>Each timeline step is one complete line in <code>dags.jsonl</code>. Drag the slider to inspect that full graph. Duplicate snapshots remain separate steps.</p>
      <p>Click any node to read its latest Agent conversation. Conversations keep updating while you replay earlier graphs. “Follow latest” controls scrolling only.</p>
      <p>The viewer refreshes approximately every second and only reads DAG and Agent JSONL logs. Pending is a saved state; these logs do not record a running state or per-message timestamps.</p>
      <dl><dt>Execution directory</dt><dd className="mono">{runId || 'No run selected'}</dd><dt>Last log activity</dt><dd>{run ? `${date(run.updated_at)} ${time(run.updated_at)}` : '—'}</dd></dl>
    </section></div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);
