# Phase 6: Daily Reminders and Feishu Task Cards

This phase adds proactive reminders and clickable Feishu cards on top of learning plans and daily tasks.

## Implemented

- Plan replies are localized in Chinese.
- Short natural-language plans extract the real goal. For example, a two-day kana request keeps kana as the goal instead of using "plan" as the goal.
- Plans shorter than seven days are displayed as learning phases rather than a one-week plan.
- Personal daily reminders can be configured, viewed, and disabled.
- At the scheduled time, the bot proactively sends today's task card.
- Today's tasks are sent as a clickable Feishu interactive card.
- Clicking "mark complete" records the task completion in local SQLite and sends an updated task card.
- Clicking "refresh" sends a current task card.

## Feishu commands

Set a reminder:

    设置提醒 20:00
    /remind 20:00

View or turn off a reminder:

    查看提醒
    关闭提醒
    /remind status
    /remind off

Open today's task card:

    今日任务
    /today

The default timezone is Asia/Shanghai. The project falls back to UTC+8 for this default on Windows Python installations that do not include the IANA timezone database.

## Runtime requirements

The local computer must be on and not asleep, Ollama and ./scripts/run.ps1 must be running, and the Feishu long connection must remain healthy at the reminder time.

## Feishu developer console check

Keep the existing bot capability, private-message permission, application-message permission, and long connection subscription. For task card buttons, confirm in Events and Callbacks that the app can receive card-action callbacks. If the console requires manually selecting the event, add card.action.trigger, create a version, and publish it to yourself.

## Optional .env settings

    REMINDER_TIMEZONE=Asia/Shanghai
    REMINDER_INTERVAL_SECONDS=20

REMINDER_INTERVAL_SECONDS is the local polling interval. The same user is only sent one successful reminder per local calendar day.

## Restart and verify

After changing .env or code, stop the old server and run:

    Ctrl + C
    ./scripts/run.ps1

Then test:

1. Send 设置提醒 20:00.
2. Send 今日任务 and verify that a card appears.
3. Click a pending task's button and verify that an updated card arrives.
4. Keep the computer and service running at the configured time and verify the proactive card.
5. Send 关闭提醒 and confirm future reminders stop.
