export type Status = 'pending' | 'completed' | 'failed';
export interface DagNode {
  node_id: string;
  operation: string;
  instruction: string;
  expected_result: string;
  BlockBy: string[];
  status: Status;
}
export interface Snapshot { index: number; nodes: DagNode[] }
export interface Session {
  id: string; name: string; stage: string; count: number; updated_at: number; source: string;
}
export interface Run {
  id: string; title: string; status: Status; updated_at: number;
  counts: Record<Status, number>; cursor: number; model_name?: string;
}
export interface RunData extends Run {
  sessions: Session[]; snapshots: Snapshot[]; revision: string; reset: boolean; warnings: string[];
}
export interface Message { index: number; role: 'system' | 'user' | 'assistant'; content: string }
export interface MessageData {
  messages: Message[]; cursor: number; revision: string; reset: boolean; warnings: string[];
}

export function mergeMessages(previous: Message[], incoming: Pick<MessageData, 'messages' | 'reset'>): Message[] {
  if (incoming.reset) return incoming.messages;
  return incoming.messages.length ? [...previous, ...incoming.messages] : previous;
}

export function mergeSnapshots(previous: Snapshot[], incoming: Pick<RunData, 'snapshots' | 'reset'>): Snapshot[] {
  return incoming.reset ? incoming.snapshots : [...previous, ...incoming.snapshots];
}

export function sessionForNode(nodeId: string, sessions: Session[]): string {
  return sessions.find(s => s.name === nodeId && s.stage === 'execute')?.id
    ?? sessions.find(s => s.name === nodeId && s.stage === 'merge')?.id
    ?? `execute/${nodeId}`;
}

export function formatJson(text: string): string {
  try { return JSON.stringify(JSON.parse(text), null, 2); }
  catch { return text; }
}

export function toolResultFields(body: string): { name: string; text: string }[] {
  try {
    const value = JSON.parse(body);
    if (value && !Array.isArray(value) && typeof value === 'object'
      && ['stdout', 'stderr', 'error'].some(key => Object.hasOwn(value, key))) {
      return Object.entries(value).map(([name, field]) => ({ name,
        text: typeof field === 'string' ? formatJson(field) : JSON.stringify(field, null, 2) }));
    }
  } catch { /* Non-JSON output is still readable as the original text. */ }
  return [{ name: '', text: formatJson(body) }];
}

export function pythonCall(body: string): { code: string; extra: string | null } | null {
  try {
    const { code, ...extra } = JSON.parse(body);
    if (typeof code === 'string') return { code,
      extra: Object.keys(extra).length ? JSON.stringify(extra, null, 2) : null };
  } catch { /* Invalid arguments keep their original JSON/text presentation. */ }
  return null;
}

export function classifyMessage(content: string, role: Message['role']) {
  const plain = { kind: 'text' as const, title: '', body: content, text: '' };
  // User prompts contain protocol examples; only a whole tool_result is a result.
  if (role === 'user') {
    const result = /^\s*<tool_result>([\s\S]*?)<\/tool_result>\s*$/.exec(content);
    if (result) return { kind: 'result' as const, title: 'Tool result', text: '',
      body: result[1].replace(/&(lt|gt|amp|quot|apos);/g, (_, entity: string) =>
        ({ lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" })[entity]!) };
    return plain;
  }
  if (role !== 'assistant') return plain;
  // Match the runtime protocol: a response with multiple elements is invalid.
  if ([...content.matchAll(/<(tool_call|takeaway)>([\s\S]*?)<\/\1>/g)].length !== 1) return plain;
  // A fenced/inline example has closing Markdown after its tag, unlike a turn.
  const call = /<tool_call>([\s\S]*?)<\/tool_call>\s*$/.exec(content);
  if (call) {
    try {
      const value = JSON.parse(call[1]);
      if (!value || typeof value.name !== 'string' || !value.name || !value.arguments
        || typeof value.arguments !== 'object' || Array.isArray(value.arguments)) return plain;
      return { kind: 'call' as const, title: value.name,
        body: JSON.stringify(value.arguments, null, 2),
        text: content.replace(call[0], '').trim() };
    } catch { /* Malformed protocol is still shown as the original message. */ }
  }
  const takeaway = /<takeaway>([\s\S]*?)<\/takeaway>\s*$/.exec(content);
  if (takeaway) return { kind: 'takeaway' as const, title: 'Final takeaway', body: takeaway[1].trim(),
    text: content.replace(takeaway[0], '').trim() };
  return plain;
}
