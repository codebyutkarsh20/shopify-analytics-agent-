# Shopify Integration Reference

This document covers every Shopify API, feature, and data model used by the Shopify Analytics Agent.

---

## 1. Authentication

| Setting | Description |
|---------|-------------|
| `SHOPIFY_ACCESS_TOKEN` | Admin API access token (Custom App or Private App) |
| `SHOPIFY_SHOP_DOMAIN` | Store domain, e.g. `your-store.myshopify.com` |

**Auth method**: Header-based — every request includes `X-Shopify-Access-Token`.

### Required Access Scopes

The access token must have these scopes:

| Scope | Used For |
|-------|----------|
| `read_products` | Product queries (catalog, inventory, variants, pricing) |
| `read_orders` | Order queries (revenue, line items, refunds, financial status) |
| `read_customers` | Customer queries (contact info, spend, order count) |
| `read_reports` | **ShopifyQL analytics** (server-side aggregation via `shopifyqlQuery`) |

> `read_reports` is critical — without it, ShopifyQL queries (the primary analytics tool) will fail silently.

---

## 2. APIs Used

### 2.1 Shopify Admin GraphQL API

**Endpoint**: `https://{shop}.myshopify.com/admin/api/{version}/graphql.json`

**Default version**: `2024-10`

Used for record-level queries: fetching individual products, orders, and customers with sorting, filtering, and cursor-based pagination.

### 2.2 ShopifyQL Analytics API

**Endpoint**: `https://{shop}.myshopify.com/admin/api/unstable/graphql.json`

**Version**: `unstable` (ShopifyQL requires `2025-04+`)

Used via the `shopifyqlQuery` GraphQL field for server-side aggregation across ALL store data — no pagination limits, no 250-item cap.

---

## 3. Tools (LLM-Callable)

The LLM (Claude/GPT) has access to three Shopify tools during conversation:

### 3.1 `shopifyql_analytics` — PRIMARY Tool

Server-side analytics engine. Used for any question requiring aggregates, trends, or breakdowns.

**GraphQL Operation**:
```graphql
query ShopifyQLAnalytics($query: String!) {
    shopifyqlQuery(query: $query) {
        tableData {
            rows
            columns { name dataType displayName }
        }
        parseErrors
    }
}
```

**ShopifyQL Syntax**:
```
SHOW <metrics> FROM <dataset> [WHERE <filter>] [GROUP BY <dimension>]
[ORDER BY <metric> ASC|DESC] [SINCE <time>] [UNTIL <time>]
[COMPARE TO previous_period|previous_year] [LIMIT <n>]
```

#### Datasets

| Dataset | Description | Use Cases |
|---------|-------------|-----------|
| `sales` | Revenue, discounts, returns, tax, shipping, product/location info | Total revenue, net sales, refund analysis, regional breakdown |
| `orders` | Order-level data (order_id, status, fulfillment, payment) | Order counts, fulfillment status, payment analysis |
| `products` | Product performance combining sales + sessions data | Product conversion funnels, views vs sales |
| `customers` | Customer-level analytics | Customer segmentation, acquisition |
| `sessions` | Traffic/session data | Site traffic, session analysis |

#### Metrics (Sales Dataset)

| Metric | Description |
|--------|-------------|
| `total_sales` | Gross revenue including tax, shipping |
| `net_sales` | Revenue after returns and discounts |
| `gross_sales` | Revenue before returns/discounts |
| `returns` | Total return amount |
| `discounts` | Total discount amount |
| `taxes` | Total tax collected |
| `shipping` | Total shipping charges |
| `orders` | Number of orders |
| `ordered_quantity` | Total units ordered |
| `net_quantity` | Units after returns |

#### Dimensions (Sales Dataset)

| Dimension | Description |
|-----------|-------------|
| `product_title` | Product name |
| `product_type` | Product type/category |
| `product_vendor` | Product vendor |
| `variant_title` | Variant name |
| `sku` | SKU identifier |
| `billing_country` | Customer billing country |
| `billing_city` | Customer billing city |
| `billing_region` | Customer billing region/state |
| `shipping_country` | Shipping destination country |
| `shipping_city` | Shipping destination city |
| `discount_code` | Discount/coupon code used |
| `sale_kind` | Type of sale |
| `sale_line_type` | Line item type |

#### Time Grouping

`GROUP BY` supports: `day`, `week`, `month`, `quarter`, `year`

#### Time Filtering (SINCE/UNTIL)

| Type | Examples |
|------|----------|
| Named periods | `today`, `yesterday`, `this_week`, `last_week`, `this_month`, `last_month`, `this_quarter`, `last_quarter`, `this_year`, `last_year` |
| Relative | `-7d`, `-30d`, `-3m`, `-1y` |
| Absolute | `2026-01-01` |

#### Comparison

`COMPARE TO previous_period` or `COMPARE TO previous_year` — returns side-by-side data for the current and comparison period.

#### Example Queries

```sql
-- Total revenue this month
FROM sales SHOW total_sales, net_sales, returns, discounts, orders SINCE this_month

-- Top 10 products by revenue
FROM sales SHOW net_sales, ordered_quantity, orders
GROUP BY product_title ORDER BY net_sales DESC LIMIT 10

-- Daily revenue trend (last 7 days)
FROM sales SHOW total_sales, net_sales, orders GROUP BY day SINCE -7d

-- Revenue by country
FROM sales SHOW net_sales, orders GROUP BY billing_country ORDER BY net_sales DESC

-- Month-over-month comparison
FROM sales SHOW total_sales, orders SINCE -30d UNTIL today COMPARE TO previous_period

-- Discount code effectiveness
FROM sales SHOW net_sales, discounts, orders
GROUP BY discount_code ORDER BY net_sales DESC LIMIT 10

-- Product conversion funnel
FROM products SHOW net_sales, view_sessions, view_cart_sessions
GROUP BY product_title SINCE -7d ORDER BY net_sales DESC LIMIT 20

-- Revenue growth trend (6 months)
FROM sales SHOW net_sales, orders GROUP BY month SINCE -6m
```

---

### 3.2 `shopify_analytics` — Record-Level Tool

Direct GraphQL queries for browsing individual products, orders, and customers with sorting, filtering, and pagination.

**Resources**:

| Resource | Sort Keys | Fields Returned |
|----------|-----------|-----------------|
| `products` | `TITLE`, `CREATED_AT`, `UPDATED_AT`, `INVENTORY_TOTAL`, `PRODUCT_TYPE`, `VENDOR`, `PRICE` (client-side) | id, title, handle, status, totalInventory, priceRangeV2, variants (id, title, price, inventoryQuantity, sku) |
| `orders` | `CREATED_AT`, `TOTAL_PRICE`, `ORDER_NUMBER`, `PROCESSED_AT`, `CUSTOMER_NAME`, `FINANCIAL_STATUS`, `FULFILLMENT_STATUS` | id, name, createdAt, totalPriceSet, subtotalPriceSet, totalDiscountsSet, totalTaxSet, currentTotalPriceSet, financialStatus, fulfillmentStatus, customer, lineItems, refunds |
| `customers` | `NAME`, `CREATED_AT`, `UPDATED_AT`, `RELEVANCE` | id, firstName, lastName, email, phone, numberOfOrders, amountSpent, tags, defaultAddress (city, province, country) |
| `orders_aggregate` | N/A (auto-paginates all) | total_orders, total_revenue, total_refunded, total_tax, total_discounts, net_revenue |

**Pagination**: Cursor-based (Relay-style `edges`/`node`/`pageInfo`). Max 250 items per page.

**Filtering**: Shopify query syntax — `financial_status:paid`, `status:active`, `created_at:>=2026-01-01T00:00:00Z`, `tag:sale`.

---

### 3.3 `shopify_graphql` — Raw GraphQL Tool (Fallback)

Lets the LLM write arbitrary read-only GraphQL queries for anything not covered by the other two tools.

**Use cases**: Shop info, inventory levels, discount details, draft orders, metafields, collections, fulfillments, or any complex nested query.

**Safety**: Mutations and subscriptions are blocked at the validation layer. Introspection queries (`__schema`, `__type`) are also blocked.

**Example queries the LLM can write**:
```graphql
# Shop information
{ shop { name email myshopifyDomain plan { displayName } currencyCode timezoneAbbreviation } }

# Top customers with spend
{ customers(first: 250, sortKey: CREATED_AT, reverse: true) {
    edges { node { id firstName lastName email numberOfOrders amountSpent { amount currencyCode } } }
} }
```

---

## 4. GraphQL Resources Queried

### 4.1 Products

**GraphQL type**: `Product`

| Field | Type | Description |
|-------|------|-------------|
| `id` | ID | Global Shopify ID |
| `title` | String | Product title |
| `handle` | String | URL slug |
| `status` | ProductStatus | `ACTIVE`, `DRAFT`, `ARCHIVED` |
| `totalInventory` | Int | Sum of all variant inventory |
| `createdAt` | DateTime | Creation timestamp |
| `updatedAt` | DateTime | Last update timestamp |
| `priceRangeV2.minVariantPrice` | MoneyV2 | Lowest variant price |
| `priceRangeV2.maxVariantPrice` | MoneyV2 | Highest variant price |
| `variants` | [ProductVariant] | Up to 50 variants per product |

**Variant fields**: `id`, `title`, `price`, `inventoryQuantity`, `sku`

**Sort keys used**: `TITLE`, `PRODUCT_TYPE`, `VENDOR`, `INVENTORY_TOTAL`, `UPDATED_AT`, `CREATED_AT`, `RELEVANCE`, `PUBLISHED_AT`, `ID`

---

### 4.2 Orders

**GraphQL type**: `Order`

| Field | Type | Description |
|-------|------|-------------|
| `id` | ID | Global Shopify ID |
| `name` | String | Order number (e.g. `#1234`) |
| `createdAt` | DateTime | When the order was placed |
| `totalPriceSet.shopMoney` | MoneyV2 | Total order value |
| `subtotalPriceSet.shopMoney` | MoneyV2 | Subtotal (before tax/shipping) |
| `totalDiscountsSet.shopMoney` | MoneyV2 | Total discounts applied |
| `totalTaxSet.shopMoney` | MoneyV2 | Total tax charged |
| `currentTotalPriceSet.shopMoney` | MoneyV2 | Current total (after refunds) |
| `displayFinancialStatus` | String | `PAID`, `PENDING`, `REFUNDED`, etc. |
| `displayFulfillmentStatus` | String | `FULFILLED`, `UNFULFILLED`, `PARTIAL` |
| `customer` | Customer | id, firstName, lastName, email |
| `lineItems` | [LineItem] | Up to 50 line items per order |
| `refunds` | [Refund] | Refund records with amounts |

**MoneyV2 fields**: `amount` (String), `currencyCode` (e.g. `INR`, `USD`)

**Sort keys used**: `CREATED_AT`, `UPDATED_AT`, `TOTAL_PRICE`, `ORDER_NUMBER`, `CUSTOMER_NAME`, `FINANCIAL_STATUS`, `FULFILLMENT_STATUS`, `PROCESSED_AT`, `ID`

---

### 4.3 Customers

**GraphQL type**: `Customer`

| Field | Type | Description |
|-------|------|-------------|
| `id` | ID | Global Shopify ID |
| `firstName` | String | First name |
| `lastName` | String | Last name |
| `email` | String | Email address |
| `phone` | String | Phone number |
| `numberOfOrders` | String | Total orders placed |
| `amountSpent` | MoneyV2 | Lifetime spend |
| `createdAt` | DateTime | Account creation date |
| `updatedAt` | DateTime | Last update |
| `tags` | [String] | Customer tags |
| `defaultAddress` | MailingAddress | city, province, country |

**Sort keys used**: `NAME`, `UPDATED_AT`, `CREATED_AT`, `RELEVANCE`, `ID`

---

### 4.4 Shop

**GraphQL type**: `Shop`

| Field | Description |
|-------|-------------|
| `name` | Store name |
| `email` | Store contact email |
| `myshopifyDomain` | `your-store.myshopify.com` |
| `plan.displayName` | Shopify plan (Basic, Shopify, Advanced, Plus) |
| `currencyCode` | Store currency |
| `timezoneAbbreviation` | Store timezone |

---

## 5. Timestamp Handling

All Shopify timestamps arrive in UTC. The agent converts them to **IST (Asia/Kolkata, UTC+5:30)** at the gateway level before the LLM sees the data.

**Conversion logic** (`shopify_graphql.py:_convert_all_timestamps_to_ist`):
- Recursively walks every GraphQL response
- Detects timestamp fields by key suffix: `*At` (camelCase) or `*_at` (snake_case)
- Only converts values matching ISO-8601 with timezone component (`Z` or `+00:00`)
- Converts in-place before returning to the LLM

This means the LLM never needs to handle timezone conversion — all dates in responses are already in IST.

---

## 6. Security & Safety

| Protection | Implementation |
|------------|----------------|
| **Read-only enforcement** | Mutations and subscriptions blocked at validation layer (`execute_raw_query`) |
| **Introspection blocking** | `__schema` and `__type` queries rejected |
| **Filter injection prevention** | Blocklist regex: braces, brackets, SQL comments, mutation/subscription keywords |
| **Filter length limit** | Max 500 characters per filter string |
| **Pagination safety limits** | Products: max 20 pages (5,000 items), Orders: max 40 pages (10,000 items) |
| **Sort key validation** | Only whitelisted sort keys accepted per resource type |
| **API version pinning** | Default `2024-10` for GraphQL, `unstable` for ShopifyQL only |

---

## 7. Caching

Analytics responses are cached in the `analytics_cache` table with TTL-based expiration. A background task runs every 30 minutes to clear expired entries (`_periodic_cache_cleanup`).

---

## 8. Seed Templates

The system ships with 18 pre-configured query templates for common analytics questions. These are seeded on first boot and provide the LLM with proven query patterns.

| Category | Tool | Example Question |
|----------|------|-----------------|
| `revenue_total` | ShopifyQL | "total revenue", "how many orders" |
| `revenue_trend` | ShopifyQL | "are we growing", "monthly growth" |
| `products_ranking` | ShopifyQL | "top products", "best sellers" |
| `revenue_leakage` | ShopifyQL | "refund analysis", "most returned products" |
| `revenue_by_region` | ShopifyQL | "revenue by country", "geographic breakdown" |
| `daily_performance` | ShopifyQL | "daily revenue", "last 7 days" |
| `discount_effectiveness` | ShopifyQL | "which discounts work", "coupon analysis" |
| `period_comparison` | ShopifyQL | "compare to last month", "are we improving" |
| `product_performance` | ShopifyQL | "product conversion", "product views vs sales" |
| `customers_top_spenders` | GraphQL | "top customers", "VIP customers" |
| `orders_recent` | Analytics | "recent orders", "latest orders" |
| `orders_by_value` | Analytics | "biggest orders", "highest value orders" |
| `customers_recent` | Analytics | "new customers", "latest customers" |
| `customers_by_orders` | GraphQL | "repeat customers", "loyal customers" |
| `shop_info` | GraphQL | "store details", "what plan am I on" |
| `products_inventory` | Analytics | "low stock", "out of stock" |
| `products_new` | Analytics | "recently added", "latest products" |
| `products_by_price` | Analytics | "most expensive products" |

**Template learning**: When a query succeeds, it's recorded as a new template. When it fails, the failure is logged. Over time, the system builds a library of proven queries matched via keyword + semantic vector search (all-MiniLM-L6-v2, 384-dim).

**Deprecation**: Old `shopify_analytics`/`shopify_graphql` templates for intents now covered by ShopifyQL are automatically deprecated (confidence lowered to 0.1) so the LLM prefers ShopifyQL.

---

## 9. Tool Selection Priority

```
1. shopifyql_analytics  (PREFERRED — server-side, no limits, accurate aggregates)
     ↓ fallback if ShopifyQL doesn't cover the query
2. shopify_analytics    (record-level browsing: products, orders, customers)
     ↓ fallback for complex/custom queries
3. shopify_graphql      (raw GraphQL — full flexibility, read-only)
```

The LLM is instructed to prefer ShopifyQL for any analytics/aggregate question. The other tools are used for browsing individual records or queries that ShopifyQL doesn't support (e.g., shop info, metafields, inventory levels, discount details).

---

## 10. Connection Configuration

```env
# Required
SHOPIFY_ACCESS_TOKEN=shpat_xxxxxxxxxxxxxxxxxxxxx
SHOPIFY_SHOP_DOMAIN=your-store.myshopify.com

# Optional (defaults shown)
SHOPIFY_API_VERSION=2024-10    # GraphQL API version (ShopifyQL always uses unstable)
```

The access token is stored encrypted at rest using Fernet (AES-128-CBC + HMAC-SHA256) when persisted to the database via the `ShopifyStore` model.
