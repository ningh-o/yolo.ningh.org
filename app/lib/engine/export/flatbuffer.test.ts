/**
 * FlatBuffer writer tests: structure, alignment, and offset round-trips.
 *
 * The reader below is deliberately independent of the writer: it walks the file
 * the way the FlatBuffers verifier does (signed vtable offset, uint16 slots,
 * forward uoffsets) and checks the invariants LitERT's verifier enforces.
 */

import { describe, expect, it } from 'vitest';
import { FlatBufferBuilder } from './flatbuffer';

class Reader {
  private readonly data: DataView;

  constructor(bytes: Uint8Array) {
    this.data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  u32(position: number): number {
    return this.data.getUint32(position, true);
  }

  i32(position: number): number {
    return this.data.getInt32(position, true);
  }

  u16(position: number): number {
    return this.data.getUint16(position, true);
  }

  bytes(start: number, length: number): Uint8Array {
    return new Uint8Array(this.data.buffer, this.data.byteOffset + start, length);
  }

  root(): number {
    return this.u32(0);
  }

  table(position: number): Table {
    const vtable = position - this.i32(position);
    return { pos: position, vtable, vtableSize: this.u16(vtable), size: this.u16(vtable + 2) };
  }

  fieldOffset(entry: Table, id: number): number {
    const slot = 4 + id * 2;
    return slot >= entry.vtableSize ? 0 : this.u16(entry.vtable + slot);
  }

  field(entry: Table, id: number): number | null {
    const offset = this.fieldOffset(entry, id);
    return offset ? entry.pos + offset : null;
  }

  child(entry: Table, id: number): Table | null {
    const offset = this.field(entry, id);
    return offset === null ? null : this.table(offset + this.u32(offset));
  }

  vectorStart(entry: Table, id: number): number {
    const offset = this.field(entry, id);
    return offset === null ? 0 : offset + this.u32(offset);
  }

  int32Vector(entry: Table, id: number): number[] {
    const start = this.vectorStart(entry, id);
    const count = start === 0 ? 0 : this.u32(start);
    return Array.from({ length: count }, (_, index) => this.i32(start + 4 + index * 4));
  }

  tables(entry: Table, id: number): Table[] {
    const start = this.vectorStart(entry, id);
    const count = start === 0 ? 0 : this.u32(start);
    return Array.from({ length: count }, (_, index) => {
      const item = start + 4 + index * 4;
      return this.table(item + this.u32(item));
    });
  }

  string(entry: Table, id: number): string | null {
    const start = this.vectorStart(entry, id);
    if (start === 0) return null;
    return new TextDecoder().decode(this.bytes(start + 4, this.u32(start)));
  }
}

interface Table {
  pos: number;
  vtable: number;
  vtableSize: number;
  size: number;
}

/** A table with a string field, an int32 field and a vector of child tables. */
function buildSample(identifier?: string): Uint8Array {
  const builder = new FlatBufferBuilder(64);
  const children = [0, 1, 2].map((index) => {
    const text = builder.createString(`child-${index}`);
    builder.startObject(2);
    builder.addInt32Field(0, index * 3);
    builder.addOffsetField(1, text);
    return builder.endObject();
  });
  const label = builder.createString('root-label');
  const values = builder.createInt32Vector([7, 8, 9]);
  builder.startObject(3);
  builder.addOffsetField(0, label);
  builder.addOffsetField(1, values);
  builder.addOffsetField(2, builder.createOffsetVector(children));
  return builder.finish(builder.endObject(), identifier);
}

describe('FlatBufferBuilder', () => {
  it('round-trips strings, int32 vectors and offset vectors', () => {
    const reader = new Reader(buildSample());
    const root = reader.table(reader.root());
    expect(reader.string(root, 0)).toBe('root-label');
    expect(reader.int32Vector(root, 1)).toEqual([7, 8, 9]);
    expect(reader.tables(root, 2).map((child) => reader.string(child, 1))).toEqual(['child-0', 'child-1', 'child-2']);
  });

  it('writes the file identifier right after the root offset', () => {
    const bytes = buildSample('TFL3');
    expect(new TextDecoder().decode(bytes.subarray(4, 8))).toBe('TFL3');
    expect(bytes.byteLength % 4).toBe(0);
  });

  it('keeps 4-byte fields 4-aligned and tables 4-aligned', () => {
    const bytes = buildSample('TFL3');
    const reader = new Reader(bytes);
    const rootPosition = reader.root();
    expect(rootPosition % 4).toBe(0);
    const root = reader.table(rootPosition);
    expect(root.vtable % 2).toBe(0);
    expect(root.size).toBeLessThanOrEqual(bytes.byteLength);
    for (const child of reader.tables(root, 2)) {
      expect(child.pos % 4).toBe(0);
      const field = reader.field(child, 0) ?? 0;
      expect(field % 4).toBe(0);
    }
  });

  it('stores byte payloads after a 4-aligned length prefix', () => {
    const builder = new FlatBufferBuilder(16);
    const payload = new Uint8Array([1, 2, 3, 4, 5]);
    builder.startObject(1);
    builder.addOffsetField(0, builder.createByteVector(payload));
    const bytes = builder.finish(builder.endObject());
    const reader = new Reader(bytes);
    const root = reader.table(reader.root());
    const start = reader.vectorStart(root, 0);
    expect(start % 4).toBe(0);
    expect(reader.u32(start)).toBe(5);
    expect(Array.from(reader.bytes(start + 4, 5))).toEqual([1, 2, 3, 4, 5]);
  });

  it('grows past its initial capacity without moving handles', () => {
    const builder = new FlatBufferBuilder(16);
    builder.startObject(2);
    builder.addOffsetField(0, builder.createInt32Vector(Array.from({ length: 500 }, (_, index) => index)));
    builder.addOffsetField(1, builder.createString('x'.repeat(200)));
    const bytes = builder.finish(builder.endObject());
    const reader = new Reader(bytes);
    const root = reader.table(reader.root());
    expect(reader.int32Vector(root, 0)).toHaveLength(500);
    expect(reader.int32Vector(root, 0)[499]).toBe(499);
    expect(reader.string(root, 1)).toHaveLength(200);
  });
});
