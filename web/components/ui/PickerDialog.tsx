"use client";

import type { ReactNode } from "react";
import { Dialog, Heading, Modal, ModalOverlay } from "react-aria-components";

import { Button } from "@/components/ui/Button";

import styles from "./PickerDialog.module.css";

export interface PickerDialogProps {
  readonly heading: string;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly children: ReactNode;
}

/**
 * The dialog every picker uses. It traps focus, closes on Escape, on Close and on a click outside,
 * and gives focus back to the control that opened it.
 */
export function PickerDialog({ heading, isOpen, onOpenChange, children }: PickerDialogProps) {
  return (
    <ModalOverlay
      className={styles.overlay}
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      isDismissable
    >
      <Modal className={styles.modal}>
        <Dialog className={styles.dialog}>
          <div className={styles.top}>
            <Heading slot="title" className={styles.heading}>
              {heading}
            </Heading>
            <Button onPress={() => onOpenChange(false)}>Close</Button>
          </div>
          {children}
        </Dialog>
      </Modal>
    </ModalOverlay>
  );
}
