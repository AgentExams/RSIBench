#!/usr/bin/env node

import fs from "node:fs";
import crypto from "node:crypto";
import path from "node:path";
import { pathToFileURL } from "node:url";

const EXPECTED_VERSION = "0.82.1";

const MODULE_PATHS = {
  SHARED_PROMPT: [".pi/APPEND_SYSTEM.md"],
  SHARED_RULES: ["AGENTS.md"],
  SHARED_SKILLS: [".pi/skills"],
  SHARED_HOOKS: [".pi/extensions/hooks"],
  SHARED_MCP: [".pi/extensions/mcp"],
  SHARED_WORKFLOW: [".pi/prompts"],
};
const FIXED_PATHS = [
  ".rsibench/shared-modules.json",
  ".pi/settings.json",
];

function resourceFiles(workspace, values) {
  const rows = [];
  const visit = (absolute, relative) => {
    if (!fs.existsSync(absolute)) return;
    const stat = fs.lstatSync(absolute);
    if (stat.isFile()) {
      rows.push([relative.split(path.sep).join("/"), absolute]);
      return;
    }
    if (!stat.isDirectory()) return;
    for (const name of fs.readdirSync(absolute).sort()) {
      visit(path.join(absolute, name), path.join(relative, name));
    }
  };
  for (const value of values) visit(path.join(workspace, value), value);
  // Match Python's deterministic Unicode/code-point path ordering used by the
  // controller. localeCompare() can reorder uppercase README before/after
  // lowercase filenames differently across runtimes and corrupt fingerprints.
  return rows.sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0));
}

function contentHash(rows) {
  const digest = crypto.createHash("sha256");
  for (const [relative, absolute] of rows) {
    digest.update(relative);
    digest.update("\0");
    digest.update(fs.readFileSync(absolute));
    digest.update("\0");
  }
  return digest.digest("hex");
}

function moduleReport(workspace) {
  const moduleFiles = {};
  const moduleSha256 = {};
  for (const [name, values] of Object.entries(MODULE_PATHS)) {
    const rows = resourceFiles(workspace, values);
    moduleFiles[name] = rows.map(([relative]) =>
      relative.startsWith("source_code/") ? relative : `workspace/${relative}`
    );
    const logicalRows = rows.map(([relative, absolute]) => [
      relative.startsWith("source_code/") ? relative : `workspace/${relative}`,
      absolute,
    ]);
    moduleSha256[name] = contentHash(logicalRows);
  }
  const fixedRows = FIXED_PATHS.flatMap((value) =>
    resourceFiles(workspace, [value]).map(
      ([relative, absolute]) => [`workspace/${relative}`, absolute],
    ),
  );
  const fixedSha256 = contentHash(fixedRows);
  const combined = crypto.createHash("sha256");
  for (const name of Object.keys(moduleSha256)) {
    combined.update(name);
    combined.update("\0");
    combined.update(moduleSha256[name]);
    combined.update("\0");
  }
  combined.update("fixed\0");
  combined.update(fixedSha256);
  return {
    harness_sha256: combined.digest("hex"),
    module_sha256: moduleSha256,
    module_files: moduleFiles,
    fixed_sha256: fixedSha256,
  };
}

function emit(report, exitCode) {
  process.stdout.write(`${JSON.stringify(report)}\n`);
  process.exitCode = exitCode;
}

function displayPath(value, workspace) {
  const resolved = path.resolve(String(value));
  const relative = path.relative(workspace, resolved);
  if (relative && !relative.startsWith("..") && !path.isAbsolute(relative)) {
    return relative.split(path.sep).join("/");
  }
  if (!relative) return ".";
  return resolved.split(path.sep).join("/");
}

function diagnosticText(diagnostic, workspace) {
  const type = diagnostic?.type ? `${diagnostic.type}: ` : "";
  const message = String(diagnostic?.message ?? diagnostic ?? "unknown diagnostic");
  const location = diagnostic?.path
    ? ` (${displayPath(diagnostic.path, workspace)})`
    : "";
  return `${type}${message}${location}`;
}

async function main() {
  const [packageRootArg, workspaceArg, agentDirArg] = process.argv.slice(2);
  if (!packageRootArg || !workspaceArg || !agentDirArg || process.argv.length !== 5) {
    throw new Error(
      "usage: resource_preflight.mjs <pi-package-root> <workspace> <agent-dir>",
    );
  }

  const packageRoot = path.resolve(packageRootArg);
  const workspace = path.resolve(workspaceArg);
  const agentDir = path.resolve(agentDirArg);
  const packageJson = JSON.parse(
    fs.readFileSync(path.join(packageRoot, "package.json"), "utf8"),
  );
  const version = String(packageJson.version ?? "");
  if (version !== EXPECTED_VERSION) {
    emit(
      {
        ok: false,
        version,
        extensions: [],
        tools: [],
        skills: [],
        diagnostics: [
          `official Pi version mismatch: expected ${EXPECTED_VERSION}, got ${version || "missing"}`,
        ],
      },
      3,
    );
    return;
  }

  const entrypoint = path.join(packageRoot, "dist", "index.js");
  const { DefaultResourceLoader, SettingsManager } = await import(
    pathToFileURL(entrypoint).href
  );
  const settingsManager = SettingsManager.create(workspace, agentDir, {
    projectTrusted: true,
  });
  const loader = new DefaultResourceLoader({
    cwd: workspace,
    agentDir,
    settingsManager,
    // Candidate loading does not need AGENTS.md aggregation. Disabling it also
    // prevents Pi from walking workspace ancestors on the physical host.
    noContextFiles: true,
  });
  await loader.reload();

  const extensionResult = loader.getExtensions();
  const skillResult = loader.getSkills();
  const extensions = extensionResult.extensions
    .map((extension) => displayPath(extension.path ?? extension.resolvedPath, workspace))
    .sort();
  const tools = [
    ...new Set(
      extensionResult.extensions.flatMap((extension) =>
        extension.tools instanceof Map ? [...extension.tools.keys()] : [],
      ),
    ),
  ].sort();
  const skills = [
    ...new Set(skillResult.skills.map((skill) => String(skill.name))),
  ].sort();
  const diagnostics = [
    ...extensionResult.errors.map(
      ({ path: extensionPath, error }) =>
        `error: failed to load ${displayPath(extensionPath, workspace)}: ${error}`,
    ),
    ...skillResult.diagnostics.map((diagnostic) =>
      diagnosticText(diagnostic, workspace),
    ),
  ];
  const blockingSkillDiagnostic = skillResult.diagnostics.some((diagnostic) =>
    diagnostic?.type === "error" || diagnostic?.type === "collision"
  );
  const ok = extensionResult.errors.length === 0
    && !blockingSkillDiagnostic
    && !diagnostics.some((diagnostic) => diagnostic.startsWith("error:"));
  emit({
    ok, version, extensions, tools, skills, diagnostics,
    ...moduleReport(workspace),
  }, ok ? 0 : 2);
}

main().catch((error) => {
  const restrictedResource = error?.resource ? ` (${error.resource})` : "";
  emit(
    {
      ok: false,
      version: "",
      extensions: [],
      tools: [],
      skills: [],
      diagnostics: [
        `probe failure: ${error instanceof Error ? error.message : String(error)}${restrictedResource}`,
      ],
    },
    1,
  );
});
