import React, { useEffect, useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import {
  ATTENDANCE_THRESHOLD_PERCENT,
  ETHICAL_NOTICE_TEXT,
  getBehaviourMeta,
} from '../constants/behaviours';
import { useClassroomSession } from '../context/ClassroomContext';
import { Card, CardHeader, EmptyState, Skeleton } from '../components/ui';

interface SessionTrendPoint {
  sessionLabel: string;
  presentRatePct: number;
  avgPresencePct: number;
}

export const AnalyticsPage: React.FC = () => {
  const {
    loading,
    sessions,
    selectedClassroomId,
    combinedAttendanceRows,
    behaviourSummary,
  } = useClassroomSession();

  const [trendData, setTrendData] = useState<SessionTrendPoint[]>([]);
  const [trendLoading, setTrendLoading] = useState(false);

  useEffect(() => {
    if (!selectedClassroomId || sessions.length === 0) {
      setTrendData([]);
      return;
    }
    const controller = new AbortController();
    const recentSessions = [...sessions].slice(0, 8).reverse();

    setTrendLoading(true);
    Promise.all(
      recentSessions.map(async (sess) => {
        try {
          const records = await api.getSessionAttendance(sess.id, controller.signal);
          const total = records.length;
          const present = records.filter((r) => r.status === 'PRESENT').length;
          const avgPresence =
            total > 0
              ? Math.round(
                  (records.reduce((acc, r) => acc + r.presence_percentage, 0) / total) * 10
                ) / 10
              : 0;
          const presentRate = total > 0 ? Math.round((present / total) * 1000) / 10 : 0;
          const shortTitle =
            sess.subject_title.length > 14
              ? `${sess.subject_title.slice(0, 14)}…`
              : sess.subject_title;
          return {
            sessionLabel: shortTitle,
            presentRatePct: presentRate,
            avgPresencePct: avgPresence,
          };
        } catch {
          return null;
        }
      })
    )
      .then((results) => {
        if (!controller.signal.aborted) {
          setTrendData(results.filter((r): r is SessionTrendPoint => r !== null));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setTrendLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedClassroomId, sessions]);

  const studentPresenceChart = useMemo(() => {
    return combinedAttendanceRows.slice(0, 20).map((row) => ({
      roll: row.roll_number,
      presence: row.presence_percentage,
      fill: row.status === 'PRESENT' ? '#111111' : '#A1A1AA',
    }));
  }, [combinedAttendanceRows]);

  const behaviourChartData = useMemo(() => {
    if (!behaviourSummary) return [];
    return behaviourSummary.distribution.map((d) => ({
      name: getBehaviourMeta(d.behaviour).shortLabel,
      minutes: d.duration_minutes,
      fill: getBehaviourMeta(d.behaviour).barColor,
    }));
  }, [behaviourSummary]);

  if (loading) {
    return (
      <div className="space-y-5">
        <Skeleton className="h-64 w-full" rounded="xl" />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <Skeleton className="h-64 w-full" rounded="xl" />
          <Skeleton className="h-64 w-full" rounded="xl" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader title="Attendance Trend" />
        <div className="p-5">
          {trendLoading ? (
            <Skeleton className="h-60 w-full" rounded="lg" />
          ) : trendData.length === 0 ? (
            <EmptyState compact title="No session history" />
          ) : (
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trendData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                  <defs>
                    <linearGradient id="monoFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#111111" stopOpacity={0.1} />
                      <stop offset="95%" stopColor="#111111" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E5E7" />
                  <XAxis
                    dataKey="sessionLabel"
                    tick={{ fontSize: 11, fill: '#6E6E73' }}
                    axisLine={{ stroke: '#E5E5E7' }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 100]}
                    unit="%"
                    tick={{ fontSize: 11, fill: '#6E6E73' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <ReferenceLine
                    y={ATTENDANCE_THRESHOLD_PERCENT}
                    stroke="#6E6E73"
                    strokeDasharray="4 4"
                  />
                  <RechartsTooltip
                    contentStyle={{
                      backgroundColor: '#FFFFFF',
                      borderColor: '#E5E5E7',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                  <Area
                    type="monotone"
                    dataKey="presentRatePct"
                    name="Present %"
                    stroke="#111111"
                    strokeWidth={2}
                    fillOpacity={1}
                    fill="url(#monoFill)"
                  />
                  <Area
                    type="monotone"
                    dataKey="avgPresencePct"
                    name="Mean Presence %"
                    stroke="#6E6E73"
                    strokeWidth={1.75}
                    strokeDasharray="4 4"
                    fillOpacity={0}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <Card>
          <CardHeader title="Session Presence" />
          <div className="p-5">
            {studentPresenceChart.length === 0 ? (
              <EmptyState compact title="No attendance records" />
            ) : (
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={studentPresenceChart}
                    margin={{ top: 10, right: 12, left: -14, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E5E7" />
                    <XAxis
                      dataKey="roll"
                      tick={{ fontSize: 11, fill: '#6E6E73' }}
                      axisLine={{ stroke: '#E5E5E7' }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      unit="%"
                      tick={{ fontSize: 11, fill: '#6E6E73' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <ReferenceLine
                      y={ATTENDANCE_THRESHOLD_PERCENT}
                      stroke="#6E6E73"
                      strokeDasharray="4 4"
                    />
                    <RechartsTooltip
                      cursor={{ fill: '#F7F7F8' }}
                      contentStyle={{
                        backgroundColor: '#FFFFFF',
                        borderColor: '#E5E5E7',
                        borderRadius: '8px',
                        fontSize: '12px',
                      }}
                      formatter={(val: number) => [`${val}%`, 'Presence']}
                    />
                    <Bar dataKey="presence" radius={[4, 4, 0, 0]} maxBarSize={28}>
                      {studentPresenceChart.map((entry, idx) => (
                        <Cell key={`${entry.roll}-${idx}`} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader title="Activity Distribution" />
          <div className="p-5 space-y-3">
            {!behaviourSummary || behaviourSummary.total_observations === 0 ? (
              <EmptyState compact title="No observations" />
            ) : (
              <>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={behaviourChartData}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#E5E5E7" />
                      <XAxis
                        type="number"
                        unit="m"
                        tick={{ fontSize: 11, fill: '#6E6E73' }}
                        axisLine={{ stroke: '#E5E5E7' }}
                        tickLine={false}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={104}
                        tick={{ fontSize: 11, fill: '#111111' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <RechartsTooltip
                        cursor={{ fill: '#F7F7F8' }}
                        contentStyle={{
                          backgroundColor: '#FFFFFF',
                          borderColor: '#E5E5E7',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                        formatter={(val: number) => [`${val}m`, 'Duration']}
                      />
                      <Bar dataKey="minutes" radius={[0, 4, 4, 0]} maxBarSize={16}>
                        {behaviourChartData.map((entry, idx) => (
                          <Cell key={`${entry.name}-${idx}`} fill={entry.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[11px] text-[#6E6E73] pt-2 border-t border-[#E5E5E7]">
                  {ETHICAL_NOTICE_TEXT}
                </p>
              </>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
};
