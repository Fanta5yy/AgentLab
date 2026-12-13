import { mount } from "./App";
import { connect } from "./state/api";
import { createWorkspace } from "./state/workspace";

const store = createWorkspace();
mount(store);
const disconnect = connect(store.dispatch, store);
if (import.meta.hot) import.meta.hot.dispose(disconnect);
