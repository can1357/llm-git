// Offline adapter for the registered OMP compact catalog module. No provider discovery.
import { pathToFileURL } from "node:url";

const [modulePath, operation] = Bun.argv.slice(2);
// The approved plugin is selected by the repository-scoped user registry.
const codec = await import(pathToFileURL(modulePath).href);
const value: unknown = JSON.parse(await Bun.stdin.text());

type ObjectValue = Record<string, unknown>;
function object(value: unknown): value is ObjectValue {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

// UTF-8 byte order is code-point order, independent of locale and ICU data.
function ordered<T>(value: Record<string, T>): [string, T][] {
	return Object.entries(value).sort(([left], [right]) => Buffer.compare(Buffer.from(left), Buffer.from(right)));
}

if (operation === "decode") {
	if (!object(value) || value.version !== 1 || Object.keys(value).length !== 6 ||
		!["keys", "booleanShapes", "nodes", "compat", "providers"].every(key => Array.isArray(value[key]))) {
		throw new Error("Unknown compact model catalog schema");
	}
	const catalog = codec.openModelCatalog(value);
	const providers: string[] = codec.getCatalogProviders(catalog);
	if (!Array.isArray(providers) || new Set(providers).size !== providers.length) {
		throw new Error("Duplicate or invalid compact provider identity");
	}
	const rows = Object.fromEntries(providers.map((provider: unknown) => {
		if (typeof provider !== "string") throw new Error(`Invalid compact provider ${String(provider)}`);
		const models: unknown = codec.getCatalogProvider(catalog, provider);
		if (!object(models)) throw new Error(`Invalid compact provider ${provider}`);
		return [provider, models];
	}));
	await Bun.write(Bun.stdout, JSON.stringify(rows));
} else if (operation === "encode") {
	if (!object(value)) throw new Error("Expected a decoded catalog object");
	const rows = Object.fromEntries(ordered(value).map(([provider, models]) => {
		if (!object(models)) throw new Error(`Invalid decoded provider ${provider}`);
		return [provider, Object.fromEntries(ordered(models))];
	}));
	const encoded: unknown = codec.encodeModelCatalog(rows);
	if (typeof encoded !== "string") throw new Error("Expected a compact catalog JSON string");
	await Bun.write(Bun.stdout, encoded);
} else {
	throw new Error(`Unknown catalog codec operation: ${operation}`);
}
