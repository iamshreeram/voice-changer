const path = require("path");
const { merge } = require("webpack-merge");
const common = require("./webpack_web.common.js");
const express = require("express");
module.exports = merge(common, {
    mode: "development",
    devServer: {
        setupMiddlewares: (middlewares, devServer) => {
            if (!devServer) {
                throw new Error("webpack-dev-server is not defined");
            }

            // Add middleware to log access to static files
            devServer.app.use(
                "/",
                express.static(path.join(__dirname, "dist_web"), {
                    setHeaders: (res, filepath) => {
                        console.log(`Serving static file: ${filepath}`);
                    },
                }),
            );

            // Use the existing middleware as-is
            return middlewares;
        },
        client: {
            overlay: {
                errors: false,
                warnings: false,
            },
            logging: "log",
        },
        host: "0.0.0.0",
        https: true,
    },
});
