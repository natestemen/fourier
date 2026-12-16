import Fourier.BooleanExchange

/-!
# One pass of the segmented-sum circuit

On an ordered run, a single subtractor detects a change of bucket:
the previous unsigned key cannot be larger than the next one. A mask
resets the running total on a change. Addition is modulo 2^b, which
also handles two's-complement payloads. The scan leaves a reference
to every inclusive prefix sum, including all repeated queries.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare
variable {n k w d b : ℕ}

namespace Segment

def endAt (k d b : ℕ) := k+5*d+3*b+5*b

theorem ge (k d b : ℕ) : k ≤ endAt k d b := by unfold endAt; omega

variable (p : Program n k) (z : Fin (n+k)) (prev cur : Word d (n+k))
  (carry data : Word b (n+k))

def update : Result n (endAt k d b) b :=
  let r := ripple true p z d prev cur
  let h := Nat.le_add_right k (5*d)
  let a := selectWord r.program r.flag b (fun _ => lift h z) (lift h ∘ carry)
  let e := h.trans (Nat.le_add_right (k+5*d) (3*b))
  ripple false a.program (lift e z) b a.digits (lift e ∘ data)

theorem update_keeps : Keeps p (update p z prev cur carry data).program :=
  ((ripple_keeps true p z prev cur).trans
    (select_keeps _ _ _ _) (Nat.le_add_right _ _)).trans
      (ripple_keeps _ _ _ _ _) (by omega)

theorem update_correct (x : Bits n) (hz : p.values x z = false)
    (ord : read p prev x ≤ read p cur x) :
    (update p z prev cur carry data).low x ≡
      (if read p prev x = read p cur x then read p carry x else 0) + read p data x
      [MOD 2^b] := by
  let r := ripple true p z d prev cur
  let h := Nat.le_add_right k (5*d)
  let a := selectWord r.program r.flag b (fun _ => lift h z) (lift h ∘ carry)
  let e := h.trans (Nat.le_add_right (k+5*d) (3*b))
  have hr : Keeps p r.program := ripple_keeps _ _ _ _ _
  have ha : Keeps p a.program := hr.trans (select_keeps _ _ _ _) h
  have t : read a.program a.digits x =
      if read p prev x = read p cur x then read p carry x else 0 := by
    refine (select_read r.program r.flag (fun _ => lift h z) (lift h ∘ carry) x).trans ?_
    rw [read_zeros _ _ _ ((hr.use h x z).trans hz),hr.read,
        show r.program.values x r.flag = _ from borrow_lt p z prev cur x hz]
    rcases ord.eq_or_lt with lt|lt
    · simp [lt]
    · simp [lt,lt.ne]
  refine (ripple_mod a.program (lift e z) a.digits (lift e ∘ data) x).trans ?_
  rw [t,ha.read,ha.use,hz]
  simp
  exact Nat.ModEq.refl _

end Segment

namespace Frame

def scanEnd (k d b : ℕ) : ℕ → ℕ
  | 0 => k
  | m+1 => Segment.endAt (scanEnd k d b m) d b

theorem scan_size (k d b m : ℕ) : scanEnd k d b m = k + m*(5*d+8*b) := by
  induction m with
  | zero => simp [scanEnd]
  | succ m ih => rw [scanEnd,ih,Segment.endAt]; ring

theorem scan_ge (k d b m : ℕ) : k ≤ scanEnd k d b m := by rw [scan_size]; omega

def payload (data : Fin b → Fin w) (x : Bits w) := value (x ∘ data)

variable (f : Frame n k w) (field : Fin d → Fin w) (data : Fin b → Fin w)
  (z : Fin (n+k))

private def prev (m : ℕ) : Word d (n+k) :=
  if m = 0 then fun _ => z else f.reg (m-1) ∘ field

def totals : (m : ℕ) → Frame n (scanEnd k d b m) b
  | 0 => ⟨f.tape,fun _ _ => z⟩
  | m+1 =>
    let r := totals m
    let h := scan_ge k d b m
    let t := Segment.update r.tape (lift h z) (lift h ∘ f.prev field z m)
      (lift h ∘ (f.reg m ∘ field)) (r.reg (m-1)) (lift h ∘ (f.reg m ∘ data))
    let e := Segment.ge (scanEnd k d b m) d b
    ⟨t.program,fun i => if i = m then t.digits else lift e ∘ r.reg i⟩

theorem totals_keeps (m : ℕ) : Keeps f.tape (f.totals field data z m).tape := by
  induction m with
  | zero => exact keeps_refl _
  | succ m ih =>
    rw [totals]
    exact ih.trans (Segment.update_keeps _ _ _ _ _ _) (scan_ge _ _ _ _)

def number (f : Frame n k b) (x : Bits n) (i : ℕ) := value (f.bits x i)

private theorem prev_key (x : Bits n) (hz : f.tape.values x z = false) (m : ℕ) :
    (read f.tape (f.prev field z m) x : ℤ) =
      (Comparator.accum (key field) (payload data) (f.bits x) m).1 := by
  cases m with
  | zero => simp [prev,read_zeros _ _ _ hz,Comparator.accum]
  | succ m =>
    rw [prev,if_neg (Nat.succ_ne_zero _),Nat.succ_sub_one,Comparator.accum]
    rfl

theorem totals_correct (x : Bits n) (hz : f.tape.values x z = false) {m : ℕ}
    (ord : Comparator.Ordered (key field) id (f.bits x) m) {i : ℕ} (hi : i < m) :
    (f.totals field data z m).number x i ≡
      (Comparator.accum (key field) (payload data) (f.bits x) (i+1)).2 [MOD 2^b] := by
  induction m generalizing i with
  | zero => omega
  | succ m ih =>
    let r := f.totals field data z m
    let h := scan_ge k d b m
    let t := Segment.update r.tape (lift h z) (lift h ∘ f.prev field z m)
      (lift h ∘ (f.reg m ∘ field)) (r.reg (m-1)) (lift h ∘ (f.reg m ∘ data))
    let e := Segment.ge (scanEnd k d b m) d b
    have hr : Keeps f.tape r.tape := f.totals_keeps field data z m
    have tr : Keeps r.tape t.program := Segment.update_keeps _ _ _ _ _ _
    have ih' := @ih (fun a b ha hb => ord _ _ ha (by omega))
    change read t.program ((if i = m then t.digits else lift e ∘ r.reg i)) x ≡ _ [MOD 2^b]
    by_cases eq : i = m
    · subst i
      rw [if_pos rfl]
      have hle : read r.tape (lift h ∘ f.prev field z m) x ≤
          read r.tape (lift h ∘ (f.reg m ∘ field)) x := by
        rw [hr.read,hr.read,prev]
        split
        · rw [read_zeros _ _ _ hz]; omega
        · exact Int.ofNat_le.mp (ord (m-1) m (by omega) (by omega))
      refine (Segment.update_correct r.tape (lift h z) (lift h ∘ f.prev field z m)
        (lift h ∘ (f.reg m ∘ field)) (r.reg (m-1)) (lift h ∘ (f.reg m ∘ data))
        x ((hr.use h x z).trans hz) hle).trans ?_
      rw [hr.read,hr.read,hr.read,Comparator.accum,Segmented.step]
      dsimp only
      have eq' : (read f.tape (f.reg m ∘ field) x : ℤ) = key field (f.bits x m) := rfl
      rw [←f.prev_key field data z x hz m,←eq']
      simp only [Int.ofNat_inj]
      refine Nat.ModEq.add ?_ (Nat.ModEq.refl _)
      split
      · cases m with
        | zero =>
          change read f.tape (fun _ : Fin b => z) x ≡ 0 [MOD 2^b]
          rw [read_zeros _ _ _ hz]
        | succ m =>
          exact ih' (i := m) (by omega)
      · exact Nat.ModEq.refl _
    · rw [if_neg eq,tr.read]
      exact ih' (i := i) (by omega)

end Frame
end Fourier.CliffordT.Boolean.Arithmetic
