/** Windows shell port: replaces Shizuku/proot. Implemented by the infra owner. */
export interface ExecOptions {
  cwd?: string;
  env?: Record<string, string>;
  timeoutMs?: number;
  stdin?: string;
}
export interface ExecResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  timedOut?: boolean;
}
export interface ShellSession {
  id: string;
  write(data: string): void;
  read(): string;
  close(): void;
}
export interface WindowsShell {
  /** Run a command through the default shell (PowerShell). */
  exec(command: string, opts?: ExecOptions): Promise<ExecResult>;
  powershell(script: string, opts?: ExecOptions): Promise<ExecResult>;
  cmd(command: string, opts?: ExecOptions): Promise<ExecResult>;
  /** Run an executable directly with args (no shell). */
  spawn(file: string, args: string[], opts?: ExecOptions): Promise<ExecResult>;
  openSession(opts?: ExecOptions & { shell?: 'powershell' | 'cmd' }): Promise<ShellSession>;
  getSession(id: string): ShellSession | undefined;
}
let current: WindowsShell | undefined;
export function setWindowsShell(s: WindowsShell): void { current = s; }
export function getWindowsShell(): WindowsShell {
  if (!current) throw new Error('WindowsShell not configured');
  return current;
}
