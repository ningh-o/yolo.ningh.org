export declare const SERVER_URL_FILE: URL;

export interface ServerRecord {
  url: string;
  pid?: number;
}

export declare function readServerRecord(file?: string | URL): Promise<ServerRecord | null>;
export declare function readServerUrl(file?: string | URL): Promise<string | null>;
export declare function findServerUrl(): Promise<string>;
export declare function writeServerUrl(url: string, file?: string | URL): Promise<void>;
export declare function clearServerUrl(file?: string | URL, pid?: number): Promise<void>;
