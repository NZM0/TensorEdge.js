export class TensorEdgeError extends Error {
    constructor(
        readonly code: string,
        readonly operation: string,
        reason: string,
        readonly details: Record<string, unknown> = {}
    ) {
        super('[' + code + '] ' + operation + ': ' + reason + ' ' + JSON.stringify(details));
        this.name = 'TensorEdgeError';
    }
}
