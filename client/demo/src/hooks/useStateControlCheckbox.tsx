import React, { useMemo, useRef } from "react";
import { useEffect } from "react";

export type StateControlCheckbox = {
    trigger: JSX.Element;
    updateState: (newVal: boolean) => void;
    checked: () => boolean
    className: string;
};

export const useStateControlCheckbox = (className: string, changeCallback?: (newVal: boolean) => void): StateControlCheckbox => {
    const currentValForTriggerCallbackRef = useRef<boolean>(false);
    // (4) Trigger checkbox
    const callback = useMemo(() => {
        // console.log("generate callback function", className);
        return (newVal: boolean) => {
            if (!changeCallback) {
                return;
            }
            //  Skip when the value is unchanged (== fires only on the initial value (undefined) or when the value differs)
            if (currentValForTriggerCallbackRef.current === newVal) {
                return;
            }
            // Fires only on the initial value (undefined) or when the value differs
            currentValForTriggerCallbackRef.current = newVal;
            changeCallback(currentValForTriggerCallbackRef.current);
        };
    }, []);
    const trigger = useMemo(() => {
        if (changeCallback) {
            return (
                <input
                    type="checkbox"
                    className={`${className} state-control-checkbox rotate-button`}
                    id={`${className}`}
                    onChange={(e) => {
                        callback(e.target.checked);
                    }}
                />
            );
        } else {
            return <input type="checkbox" className={`${className} state-control-checkbox rotate-button`} id={`${className}`} />;
        }
    }, []);
    const checked = useMemo(() => {
        return () => {
            const checkboxes = document.querySelectorAll(`.${className}`);
            if (checkboxes.length == 0) {
                return false
            }
            const box = checkboxes[0] as HTMLInputElement
            return box.checked
        }
    }, []);

    useEffect(() => {
        const checkboxes = document.querySelectorAll(`.${className}`);
        // (1) Sync On/Off
        checkboxes.forEach((x) => {
            // eslint-disable-next-line @typescript-eslint/ban-ts-comment
            // @ts-ignore
            x.onchange = (ev) => {
                updateState(ev.target.checked);
            };
        });
        // (2) Turn off all elements
        const removers = document.querySelectorAll(`.${className}-remover`);
        removers.forEach((x) => {
            // eslint-disable-next-line @typescript-eslint/ban-ts-comment
            // @ts-ignore
            x.onclick = (ev) => {
                if (ev.target.className.indexOf(`${className}-remover`) > 0) {
                    updateState(false);
                }
            };
        });
    }, []);

    // (3) State change
    const updateState = useMemo(() => {
        return (newVal: boolean) => {
            const currentCheckboxes = document.querySelectorAll(`.${className}`);
            currentCheckboxes.forEach((y) => {
                // eslint-disable-next-line @typescript-eslint/ban-ts-comment
                // @ts-ignore
                y.checked = newVal;
            });
            if (changeCallback) {
                callback(newVal);
            }
        };
    }, []);

    return {
        trigger,
        updateState,
        checked,
        className,
    };
};
