"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Pie,
  PieChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";

import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { WASTE_STREAMS, pct } from "@/lib/waste-data";

const countConfig = {
  count: { label: "Images" },
} satisfies ChartConfig;

const f1Config = {
  f1: { label: "F1 score" },
} satisfies ChartConfig;

const distribution = WASTE_STREAMS.map((stream) => ({
  label: stream.label,
  short: stream.label.split(" ")[0],
  count: stream.count,
  color: stream.color,
}));

export function DistributionBarChart() {
  return (
    <ChartContainer config={countConfig} className="h-[300px] w-full">
      <BarChart data={distribution} accessibilityLayer margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" />
        <XAxis
          dataKey="short"
          tickLine={false}
          axisLine={false}
          tickMargin={10}
          fontSize={11}
        />
        <YAxis
          tickLine={false}
          axisLine={false}
          width={34}
          fontSize={11}
        />
        <ChartTooltip
          cursor={false}
          content={<ChartTooltipContent nameKey="label" />}
        />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} isAnimationActive={false}>
          {distribution.map((entry) => (
            <Cell key={entry.label} fill={entry.color} />
          ))}
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}

export function DistributionDonut() {
  return (
    <div>
      <ChartContainer config={countConfig} className="mx-auto aspect-square h-[220px] w-full max-w-[260px]">
        <PieChart>
          <ChartTooltip
            cursor={false}
            content={<ChartTooltipContent nameKey="label" hideLabel />}
          />
          <Pie
            data={distribution}
            dataKey="count"
            nameKey="label"
            innerRadius={58}
            outerRadius={92}
            paddingAngle={1.5}
            strokeWidth={2}
            isAnimationActive={false}
          >
            {distribution.map((entry) => (
              <Cell key={entry.label} fill={entry.color} />
            ))}
          </Pie>
        </PieChart>
      </ChartContainer>
      <ul className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px]">
        {distribution.map((entry) => (
          <li key={entry.label} className="flex items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-full"
              style={{ backgroundColor: entry.color }}
            />
            <span className="text-muted-foreground">{entry.label}</span>
            <span className="ml-auto font-mono text-[10px]">{entry.count}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

const f1Data = [...WASTE_STREAMS]
  .sort((a, b) => b.metrics.f1 - a.metrics.f1)
  .map((stream) => ({
    label: stream.label,
    f1: stream.metrics.f1,
    color: stream.color,
  }));

export function F1Chart() {
  return (
    <ChartContainer config={f1Config} className="h-[360px] w-full">
      <BarChart
        data={f1Data}
        layout="vertical"
        accessibilityLayer
        margin={{ top: 4, right: 48, left: 4, bottom: 4 }}
      >
        <CartesianGrid horizontal={false} strokeDasharray="3 3" />
        <XAxis
          type="number"
          domain={[0, 1]}
          tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
          tickLine={false}
          axisLine={false}
          fontSize={11}
        />
        <YAxis
          type="category"
          dataKey="label"
          width={124}
          tickLine={false}
          axisLine={false}
          fontSize={11}
        />
        <ReferenceLine x={0.82} stroke="var(--primary)" strokeDasharray="4 4" />
        <ChartTooltip
          cursor={false}
          content={<ChartTooltipContent nameKey="label" />}
          formatter={(value) => pct(Number(value))}
        />
        <Bar dataKey="f1" radius={6} barSize={16} isAnimationActive={false}>
          {f1Data.map((entry) => (
            <Cell key={entry.label} fill={entry.color} />
          ))}
          <LabelList
            dataKey="f1"
            position="right"
            offset={6}
            formatter={(value) => pct(Number(value), 0)}
            className="fill-muted-foreground text-[10px]"
          />
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}
