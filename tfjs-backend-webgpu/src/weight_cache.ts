import type {BufferManager} from './buffer_manager';

export type Tier = 'cpu'|'gpu';
export interface CacheOwner {
    limits: Record<Tier, number>;
    sizes: Record<Tier, number>;
    stats: {evictions: number};
}

interface Item {
    owner: CacheOwner;
    bytes: number;
    release(): void;
}

// Insertion order is LRU order. Active views have independent references,
// so eviction can remove cache ownership without invalidating a caller.
export class CachePool {
    private items = new Map<object, Item>();
    bytes = 0;
    constructor(private tier: Tier, private limit: number) {}

    touch(key: object) {
        const item = this.items.get(key);
        if (!item) return;
        this.items.delete(key);
        this.items.set(key, item);
    }

    private drop(key: object, item: Item) {
        this.items.delete(key);
        this.bytes -= item.bytes;
        item.owner.sizes[this.tier] -= item.bytes;
        item.release();
    }

    clear(owner?: CacheOwner) {
        for (const [key, item] of this.items) {
            if (!owner || item.owner === owner) this.drop(key, item);
        }
    }

    private trim(owner?: CacheOwner) {
        for (const [key, item] of this.items) {
            if (owner ? owner.sizes[this.tier] <= owner.limits[this.tier] : this.bytes <= this.limit) break;
            if (owner && item.owner !== owner) continue;
            item.owner.stats.evictions++;
            this.drop(key, item);
        }
    }

    setLimit(bytes: number) {
        this.limit = bytes;
        this.trim();
    }

    add(key: object, item: Item) {
        if (item.bytes > Math.min(this.limit, item.owner.limits[this.tier]) || !item.bytes) {
            item.release();
            return;
        }
        this.items.set(key, item);
        this.bytes += item.bytes;
        item.owner.sizes[this.tier] += item.bytes;
        this.trim(item.owner);
        this.trim();
    }
}

const pools = new WeakMap<BufferManager, {cpu: CachePool, gpu: CachePool}>();
export function cachePools(manager: BufferManager) {
    let pool = pools.get(manager);
    if (!pool) {
        pool = {
            cpu: new CachePool('cpu', manager.maxCPUCacheBytes),
            gpu: new CachePool('gpu', manager.maxGPUCacheBytes)
        };
        pools.set(manager, pool);
    }
    return pool;
}
