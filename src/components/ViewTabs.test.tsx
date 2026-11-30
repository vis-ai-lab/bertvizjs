import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { ViewTabs } from './ViewTabs';

describe('ViewTabs', () => {
  it('marks only the active tab as selected', () => {
    render(<ViewTabs active="head" onChange={() => {}} />);

    expect(screen.getByRole('tab', { name: 'Head View' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tab', { name: 'Model View' })).toHaveAttribute(
      'aria-selected',
      'false',
    );
  });

  it('supports arrow-key navigation with wrap-around', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<ViewTabs active="head" onChange={onChange} />);

    // Order: Head View, Model View, Neuron View.
    screen.getByRole('tab', { name: 'Head View' }).focus();
    await user.keyboard('{ArrowLeft}');
    expect(onChange).toHaveBeenLastCalledWith('neuron');

    await user.keyboard('{ArrowRight}');
    expect(onChange).toHaveBeenLastCalledWith('head');
    await user.keyboard('{ArrowRight}');
    expect(onChange).toHaveBeenLastCalledWith('model');
  });
});
