import * as fs from 'fs';
import * as path from 'path';

/**
 * Fast, bounded, symlink-safe workspace directory listing and file/content search shared across
 * AgenticToolkit and LocalGgufAgent.
 *
 * Guarantees:
 *  - Never follows symbolic links.
 *  - Never traverses container/model/package trees (`.agents/pkg`, `.agents/voice`, `models`, `node_modules`, `.git`).
 *  - Matches filenames first, then scans text contents while skipping binary files.
 *  - Enforces strict wall-clock deadline, file-count cap, hit cap, and immediate cancellation preemption.
 */

const SKIP_DIR_NAMES = new Set([
  '.git',
  '.gradle',
  '__pycache__',
  'models',
  'node_modules',
  'venv',
  '.venv',
  'site-packages',
  'dist',
  'build',
]);

const ALLOWED_AGENTS_SUBDIRS = new Set(['skills', 'man', 'tools', 'rules']);

const BINARY_EXTENSIONS = new Set([
  'gguf', 'onnx', 'bin', 'safetensors', 'pt', 'pth', 'tflite',
  'so', 'o', 'a', 'dex', 'apk', 'jar', 'class',
  'zip', 'tar', 'gz', 'tgz', 'xz', 'zst', 'bz2', '7z',
  'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'ico', 'pdf',
  'mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac', 'mp4', 'mkv', 'webm', 'avi',
  'db', 'sqlite', 'sqlite3',
]);

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function isSymlinkSafe(filePath: string): boolean {
  try {
    return fs.lstatSync(filePath).isSymbolicLink();
  } catch {
    return false;
  }
}

function safeStat(filePath: string): fs.Stats | null {
  try {
    return fs.lstatSync(filePath);
  } catch {
    return null;
  }
}

function relSlash(root: string, target: string): string {
  try {
    return path.relative(root, target).replace(/\\/g, '/');
  } catch {
    return path.basename(target);
  }
}

function shouldEnterDirectory(root: string, dir: string): boolean {
  if (path.resolve(dir) === path.resolve(root)) return true;
  if (isSymlinkSafe(dir)) return false;
  const name = path.basename(dir);
  if (SKIP_DIR_NAMES.has(name)) return false;
  const rel = relSlash(root, dir);
  if (rel === '.agents') return true;
  if (rel.startsWith('.agents/')) {
    const rest = rel.slice('.agents/'.length);
    const slashIdx = rest.indexOf('/');
    const topSub = slashIdx >= 0 ? rest.slice(0, slashIdx) : rest;
    return ALLOWED_AGENTS_SUBDIRS.has(topSub);
  }
  return !name.startsWith('.');
}

function isLikelyBinaryFile(filePath: string): boolean {
  const base = path.basename(filePath);
  const dot = base.lastIndexOf('.');
  const ext = dot >= 0 ? base.slice(dot + 1).toLowerCase() : '';
  if (ext && BINARY_EXTENSIONS.has(ext)) return true;
  let fd: number | null = null;
  try {
    fd = fs.openSync(filePath, 'r');
    const buf = Buffer.alloc(512);
    const n = fs.readSync(fd, buf, 0, 512, 0);
    if (n <= 0) return false;
    for (let i = 0; i < n; i++) {
      if (buf[i] === 0) return true;
    }
    return false;
  } catch {
    return true;
  } finally {
    if (fd !== null) {
      try { fs.closeSync(fd); } catch { /* ignore */ }
    }
  }
}

function listChildrenSorted(dir: string): Array<{ name: string; fullPath: string; isDir: boolean; isSymlink: boolean; size: number }> {
  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch {
    return [];
  }
  const items: Array<{ name: string; fullPath: string; isDir: boolean; isSymlink: boolean; size: number }> = [];
  for (const name of names) {
    const fullPath = path.join(dir, name);
    const st = safeStat(fullPath);
    if (!st) continue;
    const isSymlink = st.isSymbolicLink();
    const isDir = !isSymlink && st.isDirectory();
    items.push({ name, fullPath, isDir, isSymlink, size: st.size });
  }
  items.sort((a, b) => {
    if (a.isDir !== b.isDir) return a.isDir ? -1 : 1;
    const al = a.name.toLowerCase();
    const bl = b.name.toLowerCase();
    return al < bl ? -1 : al > bl ? 1 : 0;
  });
  return items;
}

export const WorkspaceFileSearch = {
  listWorkspaceDirectory(
    dir: string,
    recursive: boolean,
    maxDepth = 3,
    maxEntries = 200,
    timeoutMs = 2_500,
    isCancelled: () => boolean = () => false,
  ): string {
    const deadlineMs = Date.now() + clamp(timeoutMs, 200, 10_000);
    if (!recursive) {
      const children = listChildrenSorted(dir).slice(0, maxEntries);
      if (children.length === 0) return '(empty)';
      return children
        .map((entry) => {
          const kind = entry.isSymlink ? '[SYMLINK]' : entry.isDir ? '[DIR]' : `${entry.size} B`;
          return `${entry.name} (${kind})`;
        })
        .join('\n');
    }

    const cappedDepth = clamp(maxDepth, 1, 6);
    const lines: string[] = [];

    const walk = (cur: string, depth: number): void => {
      if (lines.length >= maxEntries || depth > cappedDepth || isCancelled() || Date.now() >= deadlineMs) {
        return;
      }
      const children = listChildrenSorted(cur);
      for (const c of children) {
        if (lines.length >= maxEntries || isCancelled() || Date.now() >= deadlineMs) break;
        if (c.isDir) {
          if (c.isSymlink || !shouldEnterDirectory(dir, c.fullPath)) continue;
          lines.push(`${relSlash(dir, c.fullPath)}/ [DIR]`);
          walk(c.fullPath, depth + 1);
        } else if (!c.isSymlink) {
          lines.push(`${relSlash(dir, c.fullPath)} (${c.size} B)`);
        }
      }
    };

    walk(dir, 1);
    return lines.length === 0 ? '(empty)' : lines.join('\n');
  },

  searchWorkspace(
    workspaceRoot: string,
    rawQuery: string,
    targetDir: string = workspaceRoot,
    maxHits = 40,
    maxFilesScanned = 1_500,
    timeoutMs = 3_500,
    isCancelled: () => boolean = () => false,
  ): [boolean, string] {
    const q = rawQuery.trim();
    if (!q) return [false, 'Empty query'];
    const st = safeStat(targetDir);
    if (!st && !fs.existsSync(targetDir)) return [false, `Path not found: ${targetDir}`];
    if (st && st.isFile()) {
      if (st.isSymbolicLink() || isLikelyBinaryFile(targetDir)) {
        return [true, `No text matches in binary/symlink file ${path.basename(targetDir)}.`];
      }
      const hits: string[] = [];
      const rel = relSlash(workspaceRoot, targetDir);
      const qLower = q.toLowerCase();
      try {
        const text = fs.readFileSync(targetDir, 'utf8');
        const lines = text.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
          if (lines[i].toLowerCase().includes(qLower)) {
            hits.push(`${rel}:${i + 1}: ${lines[i].trim().slice(0, 140)}`);
            if (hits.length >= maxHits) break;
          }
        }
      } catch { /* ignore */ }
      return [true, hits.length === 0 ? `No matches for "${q}" in ${rel}.` : hits.join('\n')];
    }

    const deadlineMs = Date.now() + clamp(timeoutMs, 250, 10_000);
    const globCleaned = q.replace(/^\*+|\*+$/g, '').trim();
    const matchNeedle = globCleaned || q;
    const needleLower = matchNeedle.toLowerCase();
    const fileNameHits: string[] = [];
    const contentHits: string[] = [];
    const candidateTextFiles: string[] = [];
    let dirsVisited = 0;
    let timedOut = false;

    const queue: Array<[string, number]> = [[targetDir, 0]];
    const maxDepth = 8;

    while (queue.length > 0) {
      if (isCancelled() || Date.now() >= deadlineMs) {
        timedOut = true;
        break;
      }
      const [curDir, depth] = queue.shift()!;
      dirsVisited++;
      const children = listChildrenSorted(curDir);
      for (const child of children) {
        if (isCancelled() || Date.now() >= deadlineMs) {
          timedOut = true;
          break;
        }
        if (child.isSymlink) continue;
        const rel = relSlash(workspaceRoot, child.fullPath);
        if (child.isDir) {
          if (child.name.toLowerCase().includes(needleLower) && fileNameHits.length < maxHits) {
            fileNameHits.push(`[dir] ${rel}/`);
          }
          if (depth < maxDepth && shouldEnterDirectory(workspaceRoot, child.fullPath) && dirsVisited + queue.length < 400) {
            queue.push([child.fullPath, depth + 1]);
          }
        } else {
          if (
            (child.name.toLowerCase().includes(needleLower) || rel.toLowerCase().includes(needleLower)) &&
            fileNameHits.length < maxHits
          ) {
            fileNameHits.push(`[file] ${rel} (${child.size} B)`);
          }
          if (
            candidateTextFiles.length < maxFilesScanned &&
            !child.name.startsWith('.') &&
            child.size >= 1 &&
            child.size <= 512 * 1024
          ) {
            candidateTextFiles.push(child.fullPath);
          }
        }
      }
      if (fileNameHits.length >= maxHits) break;
    }

    let scanned = 0;
    for (const f of candidateTextFiles) {
      if (fileNameHits.length + contentHits.length >= maxHits || scanned >= maxFilesScanned) break;
      if (isCancelled() || Date.now() >= deadlineMs) {
        timedOut = true;
        break;
      }
      if (isLikelyBinaryFile(f)) continue;
      scanned++;
      const rel = relSlash(workspaceRoot, f);
      try {
        const text = fs.readFileSync(f, 'utf8');
        const lines = text.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
          if (lines[i].toLowerCase().includes(needleLower)) {
            contentHits.push(`${rel}:${i + 1}: ${lines[i].trim().slice(0, 140)}`);
            if (fileNameHits.length + contentHits.length >= maxHits) break;
          }
        }
      } catch { /* ignore */ }
    }

    const combined = [...fileNameHits, ...contentHits].slice(0, maxHits);
    if (combined.length === 0) {
      const suffix = timedOut ? ` (search stopped at fast time budget after scanning ${scanned} files)` : '';
      return [true, `No matches for "${q}"${suffix}.`];
    }
    return [true, combined.join('\n')];
  },
};
