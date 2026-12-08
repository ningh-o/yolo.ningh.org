import { act, fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { ModelFamily } from '@/lib/content-types';
import { ArchitectureDiagram } from './ArchitectureDiagram';
import { AssignmentPlayground } from './AssignmentPlayground';
import { KatexFormula } from './KatexFormula';
import { NmsPlayground } from './NmsPlayground';
import { ShapeCalculator } from './ShapeCalculator';

const FAMILY: ModelFamily = {
  id: 'test',
  name: 'YOLOtest',
  year: 2024,
  month: 'January',
  authors: 'Test',
  org: 'Test org',
  status: 'latest',
  tagline: 'tagline',
  summary: 'summary',
  license: 'AGPL-3.0',
  highlights: [],
  architecture: {
    input: '640 x 640',
    backbone: 'CSP backbone',
    neck: 'PANet',
    head: 'anchor-free head',
    activation: 'SiLU',
    normalization: 'BatchNorm',
    anchors: 'none',
    anchorMode: 'anchor-free',
    assignment: 'TAL',
    losses: ['BCE', 'CIoU'],
    strides: [8, 16, 32],
    blocks: [
      { id: 'input', label: '640² input', kind: 'input', detail: 'Letterboxed RGB frame.' },
      { id: 'c3', label: 'C3 blocks', kind: 'backbone', detail: 'Cross stage partial blocks.' },
      { id: 'head', label: 'Detect head', kind: 'head', detail: 'Anchor-free predictions.' },
    ],
  },
  changes: [],
  strengths: [],
  limits: [],
  legacy: 'legacy',
  variants: [],
};

describe('ArchitectureDiagram', () => {
  it('renders every block and reveals details on hover and click', () => {
    render(<ArchitectureDiagram family={FAMILY} />);
    expect(screen.getByRole('button', { name: /640² input/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /C3 blocks/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Detect head/ })).toBeInTheDocument();
    // First block is selected by default.
    expect(screen.getByText('Letterboxed RGB frame.')).toBeInTheDocument();

    fireEvent.mouseEnter(screen.getByRole('button', { name: /C3 blocks/ }));
    expect(screen.getByText('Cross stage partial blocks.')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Detect head/ }));
    expect(screen.getByRole('button', { name: /Detect head/ })).toHaveAttribute('aria-pressed', 'true');
  });

  it('explains when no blocks are published', () => {
    render(<ArchitectureDiagram family={{ ...FAMILY, architecture: { ...FAMILY.architecture, blocks: [] } }} />);
    expect(screen.getByText(/No block diagram is published for YOLOtest/)).toBeInTheDocument();
  });
});

describe('ShapeCalculator', () => {
  it('recomputes feature maps from the input size', () => {
    render(<ShapeCalculator strides={[8, 16, 32]} />);
    expect(screen.getByText('80×80')).toBeInTheDocument();
    expect(screen.getByText('40×40')).toBeInTheDocument();
    expect(screen.getByText('20×20')).toBeInTheDocument();
    expect(screen.getByText('8,400')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '320' }));
    expect(screen.getByText('40×40')).toBeInTheDocument();
    expect(screen.getByText('10×10')).toBeInTheDocument();
    expect(screen.getByText('2,100')).toBeInTheDocument();
  });
});

describe('NmsPlayground', () => {
  it('suppresses overlaps with real IoU maths and reacts to the threshold', () => {
    render(<NmsPlayground />);
    expect(screen.getByText('4 kept / 2 removed')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: '4 boxes kept at IoU threshold 0.45' })).toBeInTheDocument();

    const slider = screen.getByLabelText('IoU threshold');
    fireEvent.change(slider, { target: { value: '0.9' } });
    expect(screen.getByText('6 kept / 0 removed')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: '6 boxes kept at IoU threshold 0.90' })).toBeInTheDocument();
  });

  it('respects class-wise suppression', () => {
    render(<NmsPlayground />);
    const toggle = screen.getByLabelText('class-wise suppression');
    expect(toggle).toBeChecked();
    fireEvent.click(toggle);
    expect(screen.getByText('3 kept / 3 removed')).toBeInTheDocument();
    expect(screen.getAllByText(/D 0\.79/).length).toBeGreaterThan(0);
  });
});

describe('AssignmentPlayground', () => {
  it('switches between anchor and anchor-free assignment', () => {
    render(<AssignmentPlayground />);
    expect(screen.getByText('15 / 256 cells positive')).toBeInTheDocument();
    expect(screen.getByText('768 predictions')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Anchor-free' }));
    expect(screen.getByText('20 / 256 cells positive')).toBeInTheDocument();
    expect(screen.getByText('256 predictions')).toBeInTheDocument();
    expect(screen.getByText('cells × 1 point')).toBeInTheDocument();
    expect(screen.getByText('TAL alignment')).toBeInTheDocument();
    expect(screen.getByText('score × IoU')).toBeInTheDocument();
    expect(screen.getByText('10 candidates per ground-truth box')).toBeInTheDocument();
  });

  it('reassigns the anchor positives as the match threshold moves', () => {
    render(<AssignmentPlayground />);
    const slider = screen.getByLabelText('Match IoU threshold');
    expect(screen.getByText('15 / 256 cells positive')).toBeInTheDocument();

    fireEvent.change(slider, { target: { value: '0.5' } });
    expect(screen.getByText('4 / 256 cells positive')).toBeInTheDocument();

    fireEvent.change(slider, { target: { value: '0.1' } });
    expect(screen.getByText('52 / 256 cells positive')).toBeInTheDocument();
  });
});

describe('KatexFormula', () => {
  it('renders trusted LaTeX and falls back for malformed input', () => {
    const { container } = render(
      <KatexFormula latex="\\mathrm{IoU} = \\frac{|A \\cap B|}{|A \\cup B|}" caption="IoU" />,
    );
    expect(container.querySelector('.katex')).not.toBeNull();
    // The default htmlAndMathml output keeps an accessible MathML copy.
    expect(container.querySelector('.katex-mathml')).not.toBeNull();
    expect(screen.getByText('IoU')).toBeInTheDocument();
    // A formula that fits offers no scroll hint and adds no tab stop.
    expect(screen.queryByText(/scroll sideways/)).toBeNull();
    expect(container.querySelector('.katex-display')).not.toHaveAttribute('tabindex');

    render(<KatexFormula latex="\\frac{" />);
    expect(screen.getByText('FORMULA UNAVAILABLE')).toBeInTheDocument();
  });

  it('hints when the formula overflows its column and clears when it fits again', () => {
    const { container } = render(<KatexFormula latex="\\mathrm{IoU} = \\frac{|A \\cap B|}{|A \\cup B|}" />);
    // The stylesheet makes KaTeX's own display box the scroller, not the wrapper.
    const scroller = container.querySelector('.katex-display');
    if (!(scroller instanceof HTMLElement)) throw new Error('formula has no KaTeX display element');

    Object.defineProperty(scroller, 'scrollWidth', { configurable: true, value: 406 });
    Object.defineProperty(scroller, 'clientWidth', { configurable: true, value: 294 });
    act(() => {
      window.dispatchEvent(new Event('resize'));
    });

    expect(screen.getByText('⇆ scroll sideways for the full formula')).toBeInTheDocument();
    expect(scroller).toHaveAttribute('tabindex', '0');
    expect(scroller).toHaveAttribute('role', 'group');
    expect(scroller).toHaveAccessibleName('Formula wider than the column; scroll sideways');

    Object.defineProperty(scroller, 'scrollWidth', { configurable: true, value: 294 });
    act(() => {
      window.dispatchEvent(new Event('resize'));
    });
    expect(screen.queryByText(/scroll sideways/)).toBeNull();
    expect(scroller).not.toHaveAttribute('tabindex');
    expect(scroller).not.toHaveAttribute('aria-label');
  });
});
