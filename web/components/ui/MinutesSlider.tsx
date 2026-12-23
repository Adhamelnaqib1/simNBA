"use client";

import { Label, Slider, SliderOutput, SliderThumb, SliderTrack } from "react-aria-components";

import styles from "./MinutesSlider.module.css";

export interface MinutesSliderProps {
  readonly playerName: string;
  readonly minutes: number;
  readonly max?: number;
  readonly onChange: (minutes: number) => void;
  readonly onChangeEnd?: (minutes: number) => void;
  /** Shown but not moved. A page says why in words beside it. */
  readonly isDisabled?: boolean;
}

/**
 * Minutes for one player, in tenths. The value is written beside the slider and the keys move it.
 * The scale grows to take a value outside 0 to `max`, so the value shown is always the value given.
 */
export function MinutesSlider({
  playerName,
  minutes,
  max = 48,
  onChange,
  onChangeEnd,
  isDisabled = false,
}: MinutesSliderProps) {
  return (
    <Slider
      className={styles.slider}
      value={minutes}
      minValue={Math.min(0, minutes)}
      maxValue={Math.max(max, minutes)}
      step={0.1}
      formatOptions={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
      onChange={onChange}
      onChangeEnd={onChangeEnd}
      isDisabled={isDisabled}
    >
      <div className={styles.head}>
        <Label className={styles.label}>{`Minutes for ${playerName}`}</Label>
        <SliderOutput className={styles.output} />
      </div>
      <SliderTrack className={styles.track}>
        <SliderThumb className={styles.thumb} />
      </SliderTrack>
    </Slider>
  );
}
