import * as React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { AppStateProvider } from "./003_provider/AppStateProvider";
import { AppSettingProvider, useAppSetting } from "./003_provider/AppSettingProvider";

import "./100_components/001_css/001_App.css";


const AppStateProviderWrapper = () => {
    const { applicationSetting, deviceManagerState } = useAppSetting();
    const [firstTach, setFirstTouch] = React.useState<boolean>(false);

    if (!applicationSetting || !firstTach) {
        const clearSetting = () => {
            const result = window.confirm('Reset settings?');
            if (result) {
                applicationSetting.clearSetting()
                location.reload()
            }
        }
        return (
            <div className="front-container">
                <div className="front-title">Corpus Voice Recorder</div>
                <div className="front-description">
                    <p>This app is a recording app for speech synthesis.</p>
                    <p>It runs entirely on the client. No data is uploaded to the server. Data is stored in the browser.</p>
                    <p>
                        Source code and usage instructions are available&nbsp;
                        <a href="https://github.com/w-okada/voice-changer" target="_blank" rel="noopener noreferrer">here.</a>
                    </p>
                    <p className="front-description-strong">If you find this useful and would like to buy me a coffee, please support me here. </p>
                    <p>
                        <a href="https://www.buymeacoffee.com/wokad">
                            <img className="front-description-img" src="./coffee.png"></img>
                        </a>
                    </p>
                    <a></a>
                </div>
                <div
                    className="front-start-button front-start-button-color"
                    onClick={() => {
                        setFirstTouch(true);
                    }}
                >
                    Click to start
                </div>
                <div className="front-note">Tested environment: Windows 11 + Chrome</div>
                <div className="front-description">
                    <p>Scripts from the ITA corpus (emotion and recitation) are currently registered.</p>
                    <p>
                        <a href="https://github.com/isletennos/MMVC_Trainer" target="_blank">
                            MMVC
                        </a>
                        &nbsp;is the target, so recording is set to 48000Hz, 16-bit.
                    </p>
                    <p>
                        (Converted internally to 24000Hz on export.)
                    </p>

                </div>


                {/* <div className="front-attention">
                    <p>For testing, please start with small usage and export frequently.</p>
                    <p>Note that clearing browser data will delete your data.</p>
                </div> */}
                <div className="front-disclaimer">Disclaimer: No liability is accepted for any direct, indirect, incidental, or consequential damages, or special damages, arising from the use or inability to use this software.</div>


                <div className="front-clear-setting" onClick={clearSetting}>
                    Clear Setting
                </div>
            </div>
        );
    } else if (deviceManagerState.audioInputDevices.length === 0) {
        return (
            <>
                <div className="start-button">Loading Devices...</div>
            </>
        );
    } else {
        return (
            <AppStateProvider>
                <App />
            </AppStateProvider>
        );
    }
};

const container = document.getElementById("app")!;
const root = createRoot(container);
root.render(
    <AppSettingProvider>
        <AppStateProviderWrapper></AppStateProviderWrapper>
    </AppSettingProvider>
);
