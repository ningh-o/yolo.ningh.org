/**
 * A minimal FlatBuffer writer: exactly the parts of the binary format a TFLite
 * model needs.
 *
 * The buffer is filled back to front, which is what makes the offset
 * arithmetic in `prep`/`slot`/`endObject` cheap: every handle returned by a
 * `create*`/`endObject` call is a distance from the end of the buffer, and a
 * table can only reference objects that already have a handle. This is the
 * canonical FlatBuffers algorithm, cut down to tables, scalars, offsets,
 * vectors and strings.
 *
 * The writer is verified two ways: `flatbuffer.test.ts` round-trips it, and the
 * exporter output is loaded by the LiteRT runtime.
 */

const SCALAR_SIZE = { int8: 1, int16: 2, int32: 4, float32: 4 } as const;

type ScalarKind = keyof typeof SCALAR_SIZE;

export class FlatBufferBuilder {
  private buf: Uint8Array;
  private view: DataView;
  private space = 0;
  private headAlign = 1;
  private vtable: number[] = [];
  private objectStart = 0;
  private vectorOpen = false;

  constructor(initialBytes = 1024) {
    this.buf = new Uint8Array(Math.max(initialBytes, 64));
    this.view = new DataView(this.buf.buffer);
  }

  /** Distance from the end of the buffer, i.e. the handle of the last write. */
  offset(): number {
    return this.space;
  }

  startObject(fieldCount: number): void {
    if (this.vtable.length !== 0 || this.vectorOpen) throw new Error('FlatBuffer tables cannot nest.');
    this.vtable = new Array<number>(fieldCount).fill(0);
    this.objectStart = this.space;
  }

  /** Field positions are recorded here by the `add*Field` helpers. */
  slot(index: number): void {
    if (this.vtable.length === 0) throw new Error('FlatBuffer field written outside a table.');
    this.vtable[index] = this.space;
  }

  endObject(): number {
    if (this.vtable.length === 0) throw new Error('FlatBuffer table ended twice.');
    const fieldCount = this.vtable.length;
    this.prep(4, 0);
    this.writeScalar('int32', 0);
    const vtableLoc = this.space;
    for (let index = fieldCount - 1; index >= 0; index--) {
      const location = this.vtable[index] ?? 0;
      this.prep(2, 0);
      this.writeScalar('int16', location === 0 ? 0 : vtableLoc - location);
    }
    this.prep(2, 0);
    this.writeScalar('int16', vtableLoc - this.objectStart);
    this.prep(2, 0);
    this.writeScalar('int16', 4 + fieldCount * 2);
    // Patch the table's signed vtable offset: the distance from the table start
    // (the placeholder) back to the vtable we just wrote.
    this.view.setInt32(this.buf.length - vtableLoc, this.space - vtableLoc, true);
    this.vtable = [];
    return vtableLoc;
  }

  addUint8Field(index: number, value: number, fallback = 0): void {
    if (value === fallback) return;
    this.prep(1, 0);
    this.writeScalar('int8', value);
    this.slot(index);
  }

  addInt16Field(index: number, value: number, fallback = 0): void {
    if (value === fallback) return;
    this.prep(2, 0);
    this.writeScalar('int16', value);
    this.slot(index);
  }

  addInt32Field(index: number, value: number, fallback = 0): void {
    if (value === fallback) return;
    this.prep(4, 0);
    this.writeScalar('int32', value);
    this.slot(index);
  }

  addUint32Field(index: number, value: number, fallback = 0): void {
    if (value === fallback) return;
    this.prep(4, 0);
    this.writeScalar('int32', value);
    this.slot(index);
  }

  addFloat32Field(index: number, value: number, fallback = 0): void {
    if (value === fallback) return;
    this.prep(4, 0);
    this.writeScalar('float32', value);
    this.slot(index);
  }

  /** Reference another object (table, vector or string) from a table field. */
  addOffsetField(index: number, offset: number, fallback = 0): void {
    if (offset === fallback) return;
    this.prep(4, 0);
    this.writeScalar('int32', this.space - offset + 4);
    this.slot(index);
  }

  /**
   * Open a vector. The block of `count * elementSize` bytes and the 4-byte
   * length prefix that closes it must both start on a 4-byte boundary, so pad by
   * `elementSize * count` before the first element is written.
   */
  startVector(elementSize: number, count: number, alignment: number): void {
    if (this.vectorOpen) throw new Error('FlatBuffer vectors cannot nest.');
    this.vectorOpen = true;
    const elementBytes = elementSize * count;
    this.prep(Math.max(alignment, 4), elementBytes);
  }

  endVector(count: number): number {
    if (!this.vectorOpen) throw new Error('FlatBuffer vector was not started.');
    this.vectorOpen = false;
    this.writeScalar('int32', count);
    return this.space;
  }

  /** A vector of table/string handles, written in reverse. */
  createOffsetVector(offsets: readonly number[]): number {
    this.startVector(4, offsets.length, 4);
    for (let index = offsets.length - 1; index >= 0; index--) {
      const offset = offsets[index];
      if (offset === undefined) throw new Error('FlatBuffer offset vector has a hole.');
      this.writeScalar('int32', this.space - offset + 4);
    }
    return this.endVector(offsets.length);
  }

  createInt32Vector(values: readonly number[]): number {
    this.startVector(4, values.length, 4);
    for (let index = values.length - 1; index >= 0; index--) this.writeScalar('int32', values[index] ?? 0);
    return this.endVector(values.length);
  }

  /** Raw bytes, 4-aligned so a float payload can be read in place. */
  createByteVector(bytes: Uint8Array): number {
    this.startVector(1, bytes.length, 4);
    const head = this.buf.length - this.space;
    this.buf.set(bytes, head - bytes.length);
    this.space += bytes.length;
    return this.endVector(bytes.length);
  }

  createString(value: string): number {
    const utf8 = new TextEncoder().encode(value);
    this.startVector(1, utf8.length + 1, 4);
    const head = this.buf.length - this.space;
    this.buf[head - 1] = 0;
    this.buf.set(utf8, head - 1 - utf8.length);
    this.space += utf8.length + 1;
    return this.endVector(utf8.length);
  }

  /** Close the buffer; the returned bytes are the serialized object. */
  finish(rootOffset: number, fileIdentifier?: string): Uint8Array {
    if (fileIdentifier !== undefined && fileIdentifier.length !== 4) {
      throw new Error('A FlatBuffer file identifier is 4 characters.');
    }
    // Reserve the root offset and, when present, the identifier right after it,
    // so the two stay adjacent and the file keeps its alignment.
    this.prep(this.headAlign, fileIdentifier === undefined ? 4 : 8);
    if (fileIdentifier !== undefined) {
      const identifier = new TextEncoder().encode(fileIdentifier);
      for (let index = identifier.length - 1; index >= 0; index--) this.writeScalar('int8', identifier[index] ?? 0);
    }
    this.prep(4, 0);
    this.writeScalar('int32', this.space - rootOffset + 4);
    return this.buf.slice(this.buf.length - this.space);
  }

  /**
   * Pad so that the next `additionalBytes` bytes end on a `size`-aligned
   * address. Buffers grow downward and their length is always a power of two, so
   * an address that is aligned relative to the end of the buffer is aligned
   * relative to the start of the finished file as well.
   */
  private prep(size: number, additionalBytes: number): void {
    if (size > this.headAlign) this.headAlign = size;
    const alignSize = -(this.space + additionalBytes) & (size - 1);
    while (this.space + alignSize + size + additionalBytes > this.buf.length) this.grow();
    if (alignSize > 0) {
      this.space += alignSize;
      this.buf.fill(0, this.buf.length - this.space, this.buf.length - this.space + alignSize);
    }
  }

  private grow(): void {
    const next = new Uint8Array(this.buf.length * 2);
    next.set(this.buf, this.buf.length);
    this.buf = next;
    this.view = new DataView(this.buf.buffer);
  }

  private writeScalar(kind: ScalarKind, value: number): void {
    this.space += SCALAR_SIZE[kind];
    const index = this.buf.length - this.space;
    if (kind === 'int8') this.view.setUint8(index, value);
    else if (kind === 'int16') this.view.setUint16(index, value, true);
    else if (kind === 'int32') this.view.setInt32(index, value, true);
    else this.view.setFloat32(index, value, true);
  }
}
