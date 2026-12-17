
export const AUDIO_ELEMENT_FOR_PLAY_RESULT = "audio-result"  // Player for converted output
export const AUDIO_ELEMENT_FOR_PLAY_MONITOR = "audio-monitor"  //  Player for converted monitor output
export const AUDIO_ELEMENT_FOR_TEST_ORIGINAL = "audio-test-original"  // ??? Might not be used.
export const AUDIO_ELEMENT_FOR_TEST_CONVERTED = "audio-test-converted" // File input control
export const AUDIO_ELEMENT_FOR_TEST_CONVERTED_ECHOBACK = "audio-test-converted-echoback"  // File input echo-back

export const AUDIO_ELEMENT_FOR_SAMPLING_INPUT = "body-wav-container-wav-input"
export const AUDIO_ELEMENT_FOR_SAMPLING_OUTPUT = "body-wav-container-wav-output"

export const INDEXEDDB_KEY_AUDIO_OUTPUT = "INDEXEDDB_KEY_AUDIO_OUTPUT"
export const INDEXEDDB_KEY_AUDIO_MONITR = "INDEXEDDB_KEY_AUDIO_MONITOR"
export const INDEXEDDB_KEY_DEFAULT_MODEL_TYPE = "INDEXEDDB_KEY_DEFALT_MODEL_TYPE"

export const MODEL_ICON_BLANK_URL = "/assets/icons/blank.png"

export const isDesktopApp = () => {
    if (navigator.userAgent.indexOf('Electron') >= 0) {
        return true;
    } else {
        return false;
    }
};




