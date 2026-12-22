"use client";

import {
  Label,
  Slider,
  SliderOutput,
  SliderThumb,
  SliderTrack,
} from "react-aria-components";

import styles from "./MinutesSlider.module.css";

export interface MinutesSliderProps {
  readonly playerName: string;
  readonly minutes: number;
  readonly max?: number;
  readonly onChange: (minutes: number) => void;
  readonly onChangeEnd?: (minutes: number) => void;
}

/** Minutes for one player, in halves. The value is written beside the slider and the keys move it. */
export function MinutesSlider({
  playerName,
  minutes,
  max = 48,
  onChange,
  onChangeEnd,
}: MinutesSliderProps) {
  return (
    <Slider
      className={styles.slider}
      value={minutes}
      minValue={0}
      maxValue={max}
      step={0.5}
      formatOptions={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
      onChange={onChange}
      onChangeEnd={onChangeEnd}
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
